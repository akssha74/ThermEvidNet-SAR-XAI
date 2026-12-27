"""Master autonomous experiment orchestrator for locked ThermEvidNet (v27)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
EXP = ROOT / "experiments"
EVID = ROOT / "evidence"
EVID.mkdir(parents=True, exist_ok=True)


def run_train(
    dataset: str,
    model: str,
    seed: int,
    epochs: int = 12,
    backbone: str = "resnet18.a1_in1k",
    save_ckpt: bool = False,
    batch_size: int = 12,
    lr: float = 3e-4,
    out_dir: Path = None,
):
    bb_tag = "" if backbone == "resnet18.a1_in1k" else f"_{backbone.split('.')[0]}"
    if out_dir is None:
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
    print(f"\n>>> RUNNING: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def run_full_xai_for_dataset(dataset: str, te_dir: Path, bb_dir: Path, mp_dir: Path, max_images: int = 120):
    std_done = (
        (EVID / f"xai_{dataset}.json").exists()
        and (EVID / f"qual_{dataset}.npz").exists()
        and (EVID / f"prototypes_{dataset}.json").exists()
    )
    fair_done = (EVID / f"xai_fair_{dataset}.json").exists()
    if std_done and fair_done:
        print(f"[SKIP] Full + Fair XAI suite for {dataset} already complete", flush=True)
        return

    if not std_done:
        cmd = [
            PY, "-u", str(ROOT / "code/run_xai_and_prototypes.py"),
            "--dataset", dataset,
            "--te_ckpt", str(te_dir / "best_fp16.pt"),
            "--bb_ckpt", str(bb_dir / "best_fp16.pt"),
            "--mp_ckpt", str(mp_dir / "best_fp16.pt"),
            "--out_dir", str(EVID),
            "--max_images", str(max_images),
        ]
        print(f"\n>>> RUNNING STD XAI: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    if not fair_done:
        cmd_fair = [
            PY, "-u", str(ROOT / "code/xai_fair.py"),
            "--dataset", dataset,
            "--te", str(te_dir / "best_fp16.pt"),
            "--bb", str(bb_dir / "best_fp16.pt"),
            "--mp", str(mp_dir / "best_fp16.pt"),
            "--max_images", str(max_images),
        ]
        print(f"\n>>> RUNNING FAIR XAI: {' '.join(cmd_fair)}", flush=True)
        subprocess.run(cmd_fair, check=True)

    # Free transient baseline checkpoints immediately to keep disk lean
    for d in (bb_dir, mp_dir):
        ck = d / "best_fp16.pt"
        if ck.exists():
            ck.unlink()
            print(f"[CLEANUP] Removed transient checkpoint {ck}", flush=True)


def main():
    # ============================================================
    # PHASE 1: Core Seed-42 + Full & Fair Quantitative XAI (unified lr=3e-4, bs=12)
    # ============================================================
    h_te42 = run_train("hituav", "thermevid", 42, epochs=12, save_ckpt=True)
    h_bb42 = run_train("hituav", "centerdet_bb", 42, epochs=12, save_ckpt=True)
    h_mp42 = run_train("hituav", "monoproto", 42, epochs=12, save_ckpt=True)
    run_train("hituav", "blackbox_attn", 42, epochs=12)
    run_full_xai_for_dataset("hituav", h_te42, h_bb42, h_mp42, max_images=120)

    a_te42 = run_train("airesq", "thermevid", 42, epochs=12, save_ckpt=True)
    a_bb42 = run_train("airesq", "centerdet_bb", 42, epochs=12, save_ckpt=True)
    a_mp42 = run_train("airesq", "monoproto", 42, epochs=12, save_ckpt=True)
    run_train("airesq", "blackbox_attn", 42, epochs=12)
    run_full_xai_for_dataset("airesq", a_te42, a_bb42, a_mp42, max_images=120)

    # ============================================================
    # PHASE 2: Multi-Seed Replications (Seeds 43, 44)
    # ============================================================
    for seed in (43, 44):
        run_train("hituav", "thermevid", seed, epochs=12)
        run_train("hituav", "centerdet_bb", seed, epochs=12)
    for seed in (43, 44):
        run_train("airesq", "thermevid", seed, epochs=12)
        run_train("airesq", "centerdet_bb", seed, epochs=12)

    # ============================================================
    # PHASE 3: Single-Factor Ablations on HIT-UAV (Seed 42)
    # ============================================================
    for abl in ("thermevid_no_cstc", "thermevid_no_veto", "thermevid_no_proto", "thermevid_no_nwd", "thermevid_no_orth"):
        run_train("hituav", abl, 42, epochs=12)

    # ============================================================
    # PHASE 4: Vision Transformer Generality (PVT-v2-B0, ~3.8M params)
    # ============================================================
    run_train("hituav", "thermevid", 42, epochs=12, backbone="pvt_v2_b0.in1k")
    run_train("hituav", "centerdet_bb", 42, epochs=12, backbone="pvt_v2_b0.in1k")
    run_train("airesq", "thermevid", 42, epochs=12, backbone="pvt_v2_b0.in1k")
    run_train("airesq", "centerdet_bb", 42, epochs=12, backbone="pvt_v2_b0.in1k")

    # ============================================================
    # PHASE 5: 2024-2026 SOTA Comparisons (ConvNeXt-Tiny & PVT-v2-B1, d=96)
    # ============================================================
    run_train("hituav", "panet_det", 42, epochs=12, backbone="convnext_tiny.fb_in22k_ft_in1k", batch_size=12, lr=3e-4)
    run_train("hituav", "hybrid_detr", 42, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4)
    run_train("hituav", "thermevid", 42, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4)
    run_train("hituav", "thermevid", 42, epochs=12, backbone="convnext_tiny.fb_in22k_ft_in1k", batch_size=12, lr=3e-4)

    run_train("airesq", "panet_det", 42, epochs=12, backbone="convnext_tiny.fb_in22k_ft_in1k", batch_size=12, lr=3e-4)
    run_train("airesq", "hybrid_detr", 42, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4)
    run_train("airesq", "thermevid", 42, epochs=12, backbone="pvt_v2_b1.in1k", batch_size=12, lr=3e-4)
    run_train("airesq", "thermevid", 42, epochs=12, backbone="convnext_tiny.fb_in22k_ft_in1k", batch_size=12, lr=3e-4)

    # ============================================================
    # PHASE 6: Causal Intervention + Clean Latency Benchmark + Aggregation + Figures
    # ============================================================
    subprocess.run([PY, "-u", str(ROOT / "code/eval_causal_intervention.py")], check=True)
    subprocess.run([PY, "-u", str(ROOT / "code/bench_latency.py")], check=True)
    subprocess.run([PY, "-u", str(ROOT / "code/aggregate_results.py")], check=True)
    subprocess.run([PY, "-u", str(ROOT / "code/make_figures.py")], check=True)
    print("\n=== ALL EXPERIMENTS, CAUSAL INTERVENTIONS, FAIR XAI, LATENCY, AND FIGURES COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
