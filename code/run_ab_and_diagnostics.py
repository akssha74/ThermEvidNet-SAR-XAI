"""Auto-resuming orchestrator for A + B + Balanced-Proto Diagnostic + AIResQ Multi-Frame Tracking.

Total new locked runs = 18 (53 locked runs total) + 1 standalone Balanced-Proto diagnostic:
  Step 1 (~17m): Balanced-Prototype Sinkhorn diagnostic on HIT-UAV (seed 42)
  Step 2 (~2.8h, Part A): Seeds 43 & 44 for all 5 HIT-UAV single-factor ablations (10 runs)
  Step 3 (~4.7h, Part B): Seeds 43 & 44 for flagship PVT-v2-B1 SOTA pair (ThermEvidNet vs Hybrid-DETR)
                          on BOTH HIT-UAV and AIResQ (8 runs; saves seed-43 AIResQ ckpts for tracking)
  Step 4 (~1m): Re-run AIResQ multi-frame tracking (now including PVT-v2-B1 ThermEvidNet vs Hybrid-DETR),
                re-aggregate all multi-seed results, and regenerate figures.
"""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
EXP = ROOT / "experiments"


def run_train(
    dataset: str,
    model: str,
    seed: int,
    epochs: int = 12,
    backbone: str = "resnet18.a1_in1k",
    save_ckpt: bool = False,
    batch_size: int = 12,
    lr: float = 3e-4,
):
    bb_tag = "" if backbone == "resnet18.a1_in1k" else f"_{backbone.split('.')[0]}"
    out_dir = EXP / f"{dataset}_{model}{bb_tag}_s{seed}"
    if (out_dir / "metrics.json").exists() and (not save_ckpt or (out_dir / "best_fp16.pt").exists()):
        print(f"[SKIP] {out_dir.name} already complete", flush=True)
        return out_dir
    cmd = [
        PY, "-u", str(ROOT / "code/train.py"),
        "--dataset", dataset,
        "--model", model,
        "--backbone", backbone,
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        "--out_dir", str(out_dir),
    ]
    if save_ckpt:
        cmd.append("--save_ckpt")
    print(f"\n>>> [{time.strftime('%H:%M:%S')}] RUNNING: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def main():
    t0 = time.time()
    print(f"=== STARTING A+B+DIAGNOSTICS SUITE AT {time.strftime('%Y-%m-%d %H:%M:%S')} ===", flush=True)

    # STEP 1: Standalone Balanced-Prototype Sinkhorn diagnostic (~17 min)
    print("\n=== STEP 1: Balanced-Prototype Diagnostic (HIT-UAV seed 42) ===", flush=True)
    subprocess.run([PY, "-u", str(ROOT / "code/run_balanced_proto_diag.py")], check=True)

    # STEP 2 (Part A): 5 HIT-UAV single-factor ablations on seeds 43 & 44 (10 runs, ~2.8h)
    print("\n=== STEP 2 (PART A): 5 HIT-UAV Ablations x Seeds 43, 44 (10 runs) ===", flush=True)
    for seed in (43, 44):
        for abl in ("thermevid_no_cstc", "thermevid_no_veto", "thermevid_no_proto", "thermevid_no_nwd", "thermevid_no_orth"):
            run_train("hituav", abl, seed, epochs=12, backbone="resnet18.a1_in1k", batch_size=12, lr=3e-4)

    # STEP 3 (Part B): Flagship PVT-v2-B1 SOTA pairing (ThermEvidNet vs Hybrid-DETR) x Seeds 43, 44 (8 runs, ~4.7h)
    print("\n=== STEP 3 (PART B): PVT-v2-B1 SOTA Pairing (ThermEvidNet vs Hybrid-DETR) x Seeds 43, 44 ===", flush=True)
    for seed in (43, 44):
        # Save seed-43 AIResQ checkpoints so eval_multiframe_tracking.py can compare PVT-v2-B1 vs Hybrid-DETR!
        run_train("airesq", "thermevid", seed, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4, save_ckpt=(seed == 43))
        run_train("airesq", "hybrid_detr", seed, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4, save_ckpt=(seed == 43))
        run_train("hituav", "thermevid", seed, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4)
        run_train("hituav", "hybrid_detr", seed, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4)

    # STEP 4: Multi-frame tracking (now with PVT-v2-B1 + Hybrid-DETR) & Aggregation
    print("\n=== STEP 4: Multi-Frame Tracking + Aggregation ===", flush=True)
    subprocess.run([PY, "-u", str(ROOT / "code/eval_multiframe_tracking.py")], check=True)
    subprocess.run([PY, "-u", str(ROOT / "code/aggregate_results.py")], check=True)

    elapsed_h = (time.time() - t0) / 3600.0
    print(f"\n=== ALL A+B+DIAGNOSTICS COMPLETE in {elapsed_h:.2f} hours! ===", flush=True)


if __name__ == "__main__":
    main()
