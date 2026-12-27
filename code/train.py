import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import load_hituav_records, load_airesq_records, ThermalSARDataset
from models import (
    ThermEvidNet,
    CenterDetBB,
    BlackBoxAttnDet,
    MonoProtoDet,
    PANetDecoupledDet,
    HybridDETRDet,
    ThermEvidLoss,
    THERMEVID_FAST_EXACT_NAMES,
)
from metrics import decode_detections, evaluate_predictions


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(model_type: str, backbone: str = "resnet18.a1_in1k", pretrained: bool = True) -> torch.nn.Module:
    if model_type == "thermevid":
        return ThermEvidNet(backbone_name=backbone, pretrained=pretrained)
    elif model_type == "thermevid_no_cstc":
        return ThermEvidNet(backbone_name=backbone, use_cstc=False, pretrained=pretrained)
    elif model_type == "thermevid_no_veto":
        return ThermEvidNet(backbone_name=backbone, use_veto=False, pretrained=pretrained)
    elif model_type == "thermevid_no_proto":
        return ThermEvidNet(backbone_name=backbone, use_proto_shape=False, pretrained=pretrained)
    elif model_type in ("thermevid_no_nwd", "thermevid_no_orth"):
        return ThermEvidNet(backbone_name=backbone, pretrained=pretrained)
    elif model_type in ("centerdet_bb", "centerdet_bb_giou"):
        return CenterDetBB(backbone_name=backbone, pretrained=pretrained)
    elif model_type == "blackbox_attn":
        return BlackBoxAttnDet(backbone_name=backbone, pretrained=pretrained)
    elif model_type == "monoproto":
        return MonoProtoDet(backbone_name=backbone, pretrained=pretrained)
    elif model_type == "panet_det":
        return PANetDecoupledDet(backbone_name=backbone, pretrained=pretrained)
    elif model_type == "hybrid_detr":
        return HybridDETRDet(backbone_name=backbone, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def build_loss(model_type: str) -> ThermEvidLoss:
    if model_type == "thermevid_no_nwd":
        return ThermEvidLoss(use_nwd=False)
    elif model_type == "thermevid_no_orth":
        return ThermEvidLoss(use_orth_loss=False)
    elif model_type == "thermevid_no_veto":
        return ThermEvidLoss(use_veto_loss=False)
    elif model_type == "thermevid_no_proto":
        return ThermEvidLoss(use_proto_loss=False)
    elif model_type == "centerdet_bb_giou":
        return ThermEvidLoss(force_v27_box_loss=True)
    return ThermEvidLoss()


@torch.no_grad()
def run_inference(model: torch.nn.Module, records: List[Dict], device: torch.device, batch_size: int = 16) -> List[Dict]:
    model.eval()
    ds = ThermalSARDataset(records, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = []
    for batch in loader:
        x = batch["image"].to(device)
        out = model(x)
        preds.extend(decode_detections(out["probs"], out["wh"], out["off"], score_thresh=0.05))
    return preds


def evaluate_hituav_subgroups(preds: List[Dict], records: List[Dict]) -> Dict:
    subgroups = {}
    # Day vs Night
    for label, val in [("day", 0), ("night", 1)]:
        idx = [i for i, r in enumerate(records) if r["meta"].get("is_night") == val]
        if idx:
            subgroups[label] = evaluate_predictions([preds[i] for i in idx], [records[i] for i in idx])
    # Altitude bands
    for label, lo, hi in [("alt_60_80m", 60, 80), ("alt_90_100m", 90, 100), ("alt_110_130m", 110, 130)]:
        idx = [i for i, r in enumerate(records) if lo <= r["meta"].get("altitude_m", -1) <= hi]
        if idx:
            subgroups[label] = evaluate_predictions([preds[i] for i in idx], [records[i] for i in idx])
    return subgroups


def measure_latency_ms(model: torch.nn.Module, device: torch.device, n_runs: int = 40) -> float:
    model.eval()
    x = torch.randn(1, 1, 512, 640, device=device)
    with torch.no_grad():
        for _ in range(8):
            _ = model(x)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(x)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / float(n_runs)


def train_one_run(
    dataset_name: str,
    model_type: str,
    backbone: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    out_dir: str,
    save_ckpt: bool = False,
    dev: bool = False,
) -> Dict:
    set_seed(seed)
    device = get_device()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if (out_path / "metrics.json").exists() and (not save_ckpt or (out_path / "best_fp16.pt").exists()):
        print(f"SKIP existing {out_path}", flush=True)
        return json.load(open(out_path / "metrics.json"))

    if dataset_name == "hituav":
        tr_recs = load_hituav_records("train")
        va_recs = load_hituav_records("val")
        te_recs = load_hituav_records("test")
        ext_name = "airesq_all_zeroshot"
        ext_recs = load_airesq_records("all")
    elif dataset_name == "airesq":
        tr_recs = load_airesq_records("train")
        va_recs = load_airesq_records("val")
        te_recs = load_airesq_records("test")
        ext_name = "hituav_test_zeroshot"
        ext_recs = load_hituav_records("test")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    tr_ds = ThermalSARDataset(tr_recs, augment=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    model = build_model(model_type, backbone=backbone, pretrained=True).to(device)
    criterion = build_loss(model_type)
    n_params = sum(p.numel() for p in model.parameters())

    fast_params, base_params = [], []
    is_te = isinstance(model, ThermEvidNet)
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_te:
            is_fast = (n in THERMEVID_FAST_EXACT_NAMES) or n.endswith(".bias")
        else:
            is_fast = n.endswith(".bias") or (
                "encoder." not in n
                and any(k in n for k in ("raw_w", "gamma", "beta", "prototypes", "scale_gain", "scale_bias"))
            )
        if is_fast:
            fast_params.append(p)
        else:
            base_params.append(p)
    optimizer = torch.optim.AdamW([
        {"params": base_params, "lr": lr, "weight_decay": 1e-4},
        {"params": fast_params, "lr": lr * 4.0, "weight_decay": 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_val_ap50 = -1.0
    best_epoch = 0
    best_state = None
    history = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in tr_loader:
            batch_d = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(batch_d["image"])
            losses = criterion(out, batch_d, model)
            loss = losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        # Validate on matched v27 schedule (captures late cosine-annealing peaks fairly across all models)
        if ep in (1, 2, 4, 6, 8, 9, 10, 11, 12) or ep == epochs:
            va_preds = run_inference(model, va_recs, device, batch_size=batch_size)
            va_met = evaluate_predictions(va_preds, va_recs)
            history.append({"epoch": ep, "train_loss": ep_loss / max(1, n_steps), "val_AP50": va_met["AP50"], "val_NWD_AP50": va_met["NWD_AP50"]})
            if va_met["AP50"] > best_val_ap50:
                best_val_ap50 = va_met["AP50"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[{dataset_name}|{model_type}|{backbone}|s{seed}] ep {ep:02d}/{epochs} "
                f"loss={ep_loss/max(1,n_steps):.3f} val_AP50={va_met['AP50']:.4f} "
                f"val_NWD={va_met['NWD_AP50']:.4f} best={best_val_ap50:.4f}@e{best_epoch}",
                flush=True,
            )

    train_secs = time.time() - t_start

    # Load best validation checkpoint from RAM for final test & zero-shot external evaluation
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if save_ckpt:
            compact = {k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()}
            torch.save({"model": compact, "epoch": best_epoch, "val_AP50": best_val_ap50}, out_path / "best_fp16.pt")

    va_preds = run_inference(model, va_recs, device, batch_size=batch_size)
    va_met = evaluate_predictions(va_preds, va_recs)
    op_thr = float(np.clip(va_met["best_thresh_50"], 0.15, 0.70))

    if dev:  # design decisions: validation data only, test sets are never scored
        x_recs = load_airesq_records("val") if dataset_name == "hituav" else load_hituav_records("val")
        x_met = evaluate_predictions(run_inference(model, x_recs, device, batch_size=batch_size), x_recs, op_thresh=op_thr)
        res = {"dataset": dataset_name, "model_type": model_type, "seed": seed, "best_epoch": best_epoch,
               "val": va_met, "cross_val": x_met, "history": history}
        json.dump(res, open(out_path / "dev_metrics.json", "w"), indent=2)
        print(f"DEV [{dataset_name}|{model_type}|s{seed}] val AP50={va_met['AP50']:.4f} NWD={va_met['NWD_AP50']:.4f} | "
              f"cross-val AP50={x_met['AP50']:.4f} NWD={x_met['NWD_AP50']:.4f}", flush=True)
        return res

    te_preds = run_inference(model, te_recs, device, batch_size=batch_size)
    te_met = evaluate_predictions(te_preds, te_recs, op_thresh=op_thr)

    ext_preds = run_inference(model, ext_recs, device, batch_size=batch_size)
    ext_met = evaluate_predictions(ext_preds, ext_recs, op_thresh=op_thr)

    subgroups = evaluate_hituav_subgroups(te_preds, te_recs) if dataset_name == "hituav" else {}
    latency_ms = measure_latency_ms(model, device)

    res = {
        "dataset": dataset_name,
        "model_type": model_type,
        "backbone": backbone,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "n_params": n_params,
        "train_seconds": round(train_secs, 1),
        "latency_ms_mps": round(latency_ms, 2),
        "fps_mps": round(1000.0 / max(latency_ms, 1e-3), 1),
        "op_thresh_from_val": op_thr,
        "val": va_met,
        "test": te_met,
        ext_name: ext_met,
        "subgroups": subgroups,
        "history": history,
    }
    if isinstance(model, ThermEvidNet):
        res["learned_weights"] = [float(v) for v in model.get_evidence_weights().detach().cpu().tolist()]
        res["learned_bias"] = float(model.bias.detach().cpu().item())

    with open(out_path / "metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"DONE [{dataset_name}|{model_type}|s{seed}] TEST AP50={te_met['AP50']:.4f} "
        f"NWD_AP50={te_met['NWD_AP50']:.4f} FPPI_empty={te_met['FPPI_empty']:.3f} | "
        f"EXT({ext_name}) AP50={ext_met['AP50']:.4f} AP25={ext_met['AP25']:.4f} NWD_AP50={ext_met['NWD_AP50']:.4f} "
        f"FPPI_empty={ext_met['FPPI_empty']:.3f}",
        flush=True,
    )
    try:
        from record_runs import export_ledger
        export_ledger()
    except Exception:
        pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hituav", "airesq"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--backbone", default="resnet18.a1_in1k")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--dev", action="store_true", help="validation only; never touches test data")
    args = ap.parse_args()
    train_one_run(
        dataset_name=args.dataset,
        model_type=args.model,
        backbone=args.backbone,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        out_dir=args.out_dir,
        save_ckpt=args.save_ckpt,
        dev=args.dev,
    )


if __name__ == "__main__":
    main()
