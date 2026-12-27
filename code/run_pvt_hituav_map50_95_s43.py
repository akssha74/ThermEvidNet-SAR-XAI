"""Overnight queued script: after PID 30277 finishes, compute exact HIT-UAV AP@50:95
for paired PVT-v2-B1 (ThermEvidNet & Hybrid-DETR proxy, seed 43) without touching
the locked experiments/ directory."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import load_hituav_records, load_airesq_records
from eval_map50_95_existing import compute_coco_map50_95
from train import build_model, get_device, run_inference, train_one_run

TMP_ROOT = Path("/tmp/thermevid_map5095_pvt")
OUT_PATH = Path(__file__).resolve().parents[1] / "evidence" / "map50_95_pvt_hituav_s43.json"


def wait_for_pid(pid: int) -> None:
    if pid <= 0:
        return
    print(f"[QUEUE] Waiting for PID {pid} to exit before starting GPU work...", flush=True)
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            print(f"[QUEUE] PID {pid} finished at {time.strftime('%H:%M:%S')}. Starting PVT-v2-B1 HIT-UAV AP@50:95!", flush=True)
            time.sleep(5)
            return
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait_pid", type=int, default=30277)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()

    wait_for_pid(args.wait_pid)

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    hituav_test = load_hituav_records("test")
    airesq_all = load_airesq_records("all")

    results = {}
    for model_type in ["thermevid", "hybrid_detr"]:
        run_id = f"hituav_{model_type}_pvt_v2_b1_s{args.seed}"
        out_dir = TMP_ROOT / run_id
        print(f"\n[RUN] {run_id} -> {out_dir}", flush=True)
        train_one_run(
            dataset_name="hituav",
            model_type=model_type,
            backbone="pvt_v2_b1.in1k",
            seed=args.seed,
            epochs=12,
            batch_size=12,
            lr=3e-4,
            out_dir=str(out_dir),
            save_ckpt=True,
            dev=False,
        )
        meta = json.loads((out_dir / "metrics.json").read_text())
        model = build_model(model_type, backbone="pvt_v2_b1.in1k", pretrained=False)
        ck = torch.load(out_dir / "best_fp16.pt", map_location="cpu", weights_only=True)
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()})
        model = model.to(dev).eval()

        id_preds = run_inference(model, hituav_test, dev, batch_size=16)
        id_map = compute_coco_map50_95(id_preds, hituav_test)
        zs_preds = run_inference(model, airesq_all, dev, batch_size=16)
        zs_map = compute_coco_map50_95(zs_preds, airesq_all)

        results[run_id] = {
            "dataset": "hituav",
            "model_type": model_type,
            "backbone": "pvt_v2_b1.in1k",
            "seed": args.seed,
            "test_metrics": meta["test"],
            "in_domain": id_map,
            "zero_shot": zs_map,
        }
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(
            f"[DONE] {run_id}: ID AP50={id_map['AP50']*100:.2f} AP50:95={id_map['AP50_95']*100:.2f} "
            f"AP75={id_map['AP75']*100:.2f} | ZS AP50:95={zs_map['AP50_95']*100:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
