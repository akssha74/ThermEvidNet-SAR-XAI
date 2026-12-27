# ThermEvidNet: Physically Grounded Evidence-Decomposed Network for Explainable Thermal UAV Victim Localization in Search and Rescue

Official PyTorch implementation for **ThermEvidNet**, an intrinsically explainable anchor-free detector for tiny-target long-wave infrared (LWIR) UAV search and rescue (SAR).

## Architecture Overview

At every stride-4 location $(u, v)$ on a $512 \times 640$ thermal frame, ThermEvidNet decomposes the victim logit through an exact signed additive law over four non-negative evidence potentials:

$$z(u, v) = w_{\mathrm{hot}}\tilde{E}_{\mathrm{hot}}(u,v) + w_{\mathrm{shape}}\tilde{E}_{\mathrm{shape}}(u,v) + w_{\mathrm{ctx}}\tilde{E}_{\mathrm{ctx}}(u,v) - w_{\mathrm{veto}}\tilde{E}_{\mathrm{veto}}(u,v) + b$$

- **CSTC Stem (`code/models.py`)**: Differentiable 4-scale center-surround Signal-to-Clutter Ratio (SCR) maps strictly invariant to positive affine sensor gain/offset shifts.
- **LeanHRFPN + PreNorm-AIFI + Detail Path**: Supports ResNet-18, PVT-v2-B0, PVT-v2-B1, and ConvNeXt-Tiny backbones.
- **PDE-Bottleneck**: Thermal prominence ($\tilde{E}_{\mathrm{hot}}$), human-silhouette prototypes ($\tilde{E}_{\mathrm{shape}}$), terrain context ($\tilde{E}_{\mathrm{ctx}}$), and an unsupervised, human-shielded subtractive clutter veto ($\tilde{E}_{\mathrm{veto}}$) trained from person boxes alone, supporting $0\,\text{ms}$ four-cue explanation cards and test-time veto control ($\alpha_{\mathrm{veto}}$).

## Repository Layout

```text
code/
├── models.py                       # ThermEvidNet, CSTC stem, PDE-Bottleneck, and all controlled baselines/proxies
├── datasets.py                     # Zero-leakage HIT-UAV and AIResQ flight-date loaders & augmentations
├── metrics.py                      # AP@50, AP@25, NWD-AP@50, op-F1@50, FPPI_empty, ECE_50
├── train.py                        # Unified 12-epoch training & validation-only (--dev) threshold selection
├── test_sentinels.py               # Affine SCR invariance, zero-overlap split, and logit-additivity sentinels
├── run_master_suite.py             # Core multi-seed training orchestrator
├── run_ab_and_diagnostics.py       # 3-seed ablations, PVT-v2-B1 pairing, Sinkhorn diagnostic, tracking
├── run_external_official_sota.py   # 3-seed official Ultralytics YOLO11s & RT-DETR-L external benchmark
├── eval_map50_95_existing.py       # COCO AP@50:95 / AP@75 evaluation on saved checkpoints
├── run_pvt_hituav_map50_95_s43.py  # Paired HIT-UAV PVT-v2-B1 AP@50:95 audit
├── xai_eval.py                     # Standard XAI suite (EBPG, PG, Mask-Dice, Insertion/Deletion, veto AUROC)
├── xai_fair.py                     # Equal-Footing Fair XAI protocol (native, uniform ×p̂, prob_only, 95% CIs)
├── run_xai_and_prototypes.py       # Qualitative XAI panels and prototype retrieval
├── eval_causal_intervention.py     # Causal channel zeroing and α_veto vs. global τ matched-recall sweeps
├── run_balanced_proto_diag.py      # Sinkhorn-Knopp optimal-transport prototype-assignment ablation
├── eval_multiframe_tracking.py     # Causal motion-compensated EMA multi-frame tracking (AIResQ 20240722)
├── bench_latency.py                # Clean MPS/GPU forward and post-hoc CAM latency benchmark
├── aggregate_results.py            # Multi-seed summary aggregation
├── record_runs.py                  # Experiment run ledger recorder
├── make_figures.py                 # Publication figure generator
└── post_suite.sh                   # End-to-end post-training XAI & latency wrapper
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets

Both benchmarks are publicly available under open scientific licenses:
- **HIT-UAV**: Suo et al., *Scientific Data* 10:227 (2023)
- **AIResQ**: Büttner et al., *Scientific Data* 13:995 (2026)

Point the data loader to your local dataset directories via environment variables (or place them under `./data/`):

```bash
export HITUAV_JSON_DIR="/path/to/hituav/normal_json/annotations"
export HITUAV_IMG_DIR="/path/to/hituav/images"
export AIRESQ_ROOT="/path/to/airesq/Benchmark"
```

## Quick Start

```bash
# 1. Verify zero-leakage splits, affine SCR invariance, and exact additive logit identity
python code/test_sentinels.py

# 2. Train ThermEvidNet (PVT-v2-B1) on HIT-UAV or AIResQ
python code/train.py --dataset hituav --model thermevid --backbone pvt_v2_b1 --seed 42 --epochs 12 --batch_size 12 --lr 3e-4 --save_ckpt
python code/train.py --dataset airesq --model thermevid --backbone pvt_v2_b1 --seed 42 --epochs 12 --batch_size 12 --lr 3e-4 --save_ckpt

# 3. Run full controlled suite & diagnostics
python code/run_master_suite.py
python code/run_ab_and_diagnostics.py

# 4. Run 3-seed external official Ultralytics YOLO11s & RT-DETR-L reference benchmark
python code/run_external_official_sota.py --seeds 42,43,44 --yolo_epochs 30 --rtdetr_epochs 12

# 5. Run Equal-Footing Fair XAI, causal intervention, and multi-frame tracking audits
python code/xai_fair.py --dataset hituav
python code/eval_causal_intervention.py
python code/eval_multiframe_tracking.py
```

## License

Released under the [MIT License](LICENSE).
