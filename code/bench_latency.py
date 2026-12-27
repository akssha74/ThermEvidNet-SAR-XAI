"""Forward and explanation latency for all detectors, measured in one session with nothing else training."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from train import build_model
from xai_eval import compute_posthoc_cam

ROOT = Path(__file__).resolve().parents[1]
R18, B0, CNX, B1 = "resnet18.a1_in1k", "pvt_v2_b0.in1k", "convnext_tiny.fb_in22k_ft_in1k", "pvt_v2_b1.in1k"
CONFIGS = [("thermevid", R18), ("centerdet_bb", R18), ("blackbox_attn", R18), ("monoproto", R18),
           ("thermevid", B0), ("centerdet_bb", B0),
           ("thermevid", B1), ("hybrid_detr", B1),
           ("thermevid", CNX), ("panet_det", CNX)]


def main():
    dev = torch.device("mps")
    x = torch.rand(1, 1, 512, 640, device=dev)
    models = {f"{m}|{b.split('.')[0]}": build_model(m, b, pretrained=False).to(dev).eval() for m, b in CONFIGS}
    t = {k: [] for k in models}
    with torch.no_grad():
        for rep in range(6):  # interleaved; first repetition is warm-up
            for k, m in models.items():
                torch.mps.synchronize()
                t0 = time.perf_counter()
                for _ in range(30):
                    m(x)
                torch.mps.synchronize()
                if rep:
                    t[k].append((time.perf_counter() - t0) * 1000 / 30)
    res = {"forward_ms": {k: {"median": float(np.median(v)), "min": min(v), "max": max(v),
                              "n_params": sum(p.numel() for p in models[k].parameters())} for k, v in t.items()}}
    bb = models["centerdet_bb|resnet18"]
    cam = {}
    for meth in ("gradcam", "layercam", "hirescam", "input_grad"):
        # compute_posthoc_cam time includes its own forward pass
        v = [compute_posthoc_cam(bb, x, method=meth)[1] for _ in range(35)][5:]
        cam[meth] = float(np.median(v))
    res["bb_forward_plus_explanation_ms"] = cam
    (ROOT / "evidence" / "latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
