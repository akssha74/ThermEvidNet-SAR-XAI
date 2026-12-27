"""Like-for-like XAI comparison.

Why this exists: the ThermEvidNet saliency definition in xai_eval.py was chosen among several
candidates on the first 25 positive HIT-UAV test frames, and it is multiplied by the detector's
own probability map while the CAM baselines are not. Here
  * those 25 frames are excluded,
  * every method is scored both without and with multiplication by its own probability map,
  * the probability map alone is scored as a control for each detector,
  * the original ThermEvidNet definition (no bias offset) is reported next to the selected one,
  * per-frame values are kept and paired bootstrap intervals are computed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from datasets import IMG_H, IMG_W, ThermalSARDataset, load_airesq_records, load_hituav_records
from models import CenterDetBB, MonoProtoDet, ThermEvidNet
from run_xai_and_prototypes import load_fp16_model
from xai_eval import _normalize_map, build_gt_mask, insertion_deletion_auc, localization_metrics

ROOT = Path(__file__).resolve().parents[1]
N_TUNING_FRAMES = 25
KEYS = ("ebpg", "pg_hit", "iou", "dice", "ins_auc", "del_auc")


def up(m):
    return F.interpolate(m, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)


def bb_maps(model, x):
    acts, grads = [], []

    def hook(_m, _i, o):
        acts.append(o)
        o.register_hook(lambda g: grads.append(g))

    xr = x.detach().clone().requires_grad_(True)
    h = model.backbone.out_conv.register_forward_hook(hook)
    try:
        out = model(xr)
        flat = out["logits"].view(-1)
        torch.topk(flat, k=16).values.sum().backward()
    finally:
        h.remove()
    model.zero_grad(set_to_none=True)
    a, g, p = acts[0].detach(), grads[0].detach(), out["probs"].detach()
    raw = {
        "bb_gradcam": F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True)),
        "bb_layercam": F.relu((F.relu(g) * a).sum(1, keepdim=True)),
        "bb_hirescam": F.relu((g * a).sum(1, keepdim=True)),
    }
    maps = {}
    for k, m in raw.items():
        maps[k + "|native"] = up(m)
        maps[k + "|xprob"] = up(m * p)
    ig = (xr.grad.detach() * x).abs()
    maps["bb_input_grad|native"] = ig
    maps["bb_input_grad|xprob"] = ig * up(p)
    maps["bb_prob_only|control"] = up(p)
    return maps


@torch.no_grad()
def te_maps(model, x):
    o = model(x)
    phi = o["phi_hot"] + o["phi_shape"] + o["phi_ctx"] + o["phi_veto"]
    p = o["probs"]
    maps = {}
    for name, m in (("te_original", F.relu(phi)), ("te_selected", F.relu(phi + 0.5 * o["bias"]))):
        maps[name + "|native"] = up(m)
        maps[name + "|xprob"] = up(m * p)
    maps["te_prob_only|control"] = up(p)
    return maps


@torch.no_grad()
def mp_maps(model, x):
    o = model(x)
    s = F.relu(o["pos_sims"].max(1, keepdim=True).values)
    return {
        "mp|native": up(s),
        "mp|xprob": up(s * o["probs"]),
        "mp_prob_only|control": up(o["probs"]),
    }


def boot(d, n=5000, seed=0):
    d = np.asarray(d)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hituav", "airesq"])
    ap.add_argument("--te", required=True)
    ap.add_argument("--bb", required=True)
    ap.add_argument("--mp", required=True)
    ap.add_argument("--max_images", type=int, default=120)
    a = ap.parse_args()
    dev = torch.device("mps")
    te = load_fp16_model(ThermEvidNet(pretrained=False), a.te, dev)
    bb = load_fp16_model(CenterDetBB(pretrained=False), a.bb, dev)
    mp = load_fp16_model(MonoProtoDet(pretrained=False), a.mp, dev)

    recs = load_hituav_records("test") if a.dataset == "hituav" else load_airesq_records("test")
    pos = [i for i, r in enumerate(recs) if r["boxes"]]
    excluded = N_TUNING_FRAMES if a.dataset == "hituav" else 0
    pos = pos[excluded:]
    n = min(a.max_images, len(pos))
    sel = [pos[int(i * len(pos) / n)] for i in range(n)]
    ds = ThermalSARDataset(recs, augment=False)

    per = {}
    for i in sel:
        x = ds[i]["image"].unsqueeze(0).to(dev)
        boxes = recs[i]["boxes"]
        gt = build_gt_mask(boxes, pad_px=4)
        for model, fn in ((te, te_maps), (bb, bb_maps), (mp, mp_maps)):
            for name, m in fn(model, x).items():
                sal = _normalize_map(m[0, 0].cpu().numpy())
                r = localization_metrics(sal, gt)
                r.update({k: v for k, v in insertion_deletion_auc(model, x, sal, boxes).items() if k in KEYS})
                for k in KEYS:
                    per.setdefault(name, {}).setdefault(k, []).append(float(r[k]))

    out = {
        "dataset": a.dataset, "n_images": n, "n_excluded_tuning_frames": excluded,
        "checkpoints": {"te": a.te, "bb": a.bb, "mp": a.mp},
        "mean": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in per.items()},
        "paired_te_selected_minus": {},
        "per_image": per,
    }
    for proto in ("native", "xprob"):
        ref = per[f"te_selected|{proto}"]
        for m in per:
            if m.endswith("|" + proto) and not m.startswith("te_selected"):
                out["paired_te_selected_minus"][m] = {
                    k: boot(np.array(ref[k]) - np.array(per[m][k])) for k in KEYS}
    ref = per["te_selected|xprob"]
    out["paired_te_selected_minus"]["te_prob_only|control"] = {
        k: boot(np.array(ref[k]) - np.array(per["te_prob_only|control"][k])) for k in KEYS}
    (ROOT / "evidence" / f"xai_fair_{a.dataset}.json").write_text(json.dumps(out, indent=1))
    for m, d in out["mean"].items():
        print(f"{a.dataset} {m:26s}", " ".join(f"{k}={v:.3f}" for k, v in d.items()), flush=True)


if __name__ == "__main__":
    main()
