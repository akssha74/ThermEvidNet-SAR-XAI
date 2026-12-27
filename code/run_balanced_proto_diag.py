"""Standalone Balanced-Prototype Diagnostic for ThermEvidNet (HIT-UAV, Seed 42).

Does NOT mutate locked models.py. Replaces winner-take-all max(dim=-1) prototype pull in training
with 3-step Sinkhorn-Knopp doubly-stochastic optimal transport assignment over all K_p=8 human
prototypes and K_c=8 clutter prototypes so every prototype specializes across distinct thermal
morphologies, while keeping exact inference architecture (11,615,363 params, 0 ms extra latency).
"""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import load_hituav_records, load_airesq_records, ThermalSARDataset
from metrics import evaluate_predictions
from models import (
    ThermEvidNet,
    ThermEvidLoss,
    THERMEVID_FAST_EXACT_NAMES,
    _gather_feat,
    mine_hard_thermal_clutter,
)
from run_xai_and_prototypes import retrieve_prototype_patches
from train import (
    set_seed,
    get_device,
    run_inference,
    evaluate_hituav_subgroups,
    measure_latency_ms,
)
from xai_eval import evaluate_xai_suite


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "experiments" / "hituav_thermevid_balanced_proto_s42"
EVID = ROOT / "evidence"


@torch.no_grad()
def sinkhorn_assign(sims: torch.Tensor, tau: float = 0.07, n_iters: int = 3) -> torch.Tensor:
    """Compute doubly-stochastic Sinkhorn-Knopp assignment Q (N, K) with uniform prototype marginals."""
    N, K = sims.shape
    if N < 2:
        return F.softmax(sims / tau, dim=-1)
    # Stabilize exponentiation
    s = (sims - sims.max(dim=-1, keepdim=True).values) / tau
    Q = torch.exp(s).clamp_min(1e-8)
    for _ in range(n_iters):
        # Uniform column sum -> each prototype gets equal total mass N/K
        Q = Q / Q.sum(dim=0, keepdim=True).clamp_min(1e-8) * (float(N) / float(K))
        # Unit row sum -> each instance has valid probability distribution over K prototypes
        Q = Q / Q.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return Q


class SinkhornBalancedThermEvidLoss(ThermEvidLoss):
    """Exact ThermEvidLoss with 3-step Sinkhorn balanced prototype assignment replacing winner-take-all max."""

    def __init__(self, sinkhorn_tau: float = 0.07, w_bal_clut: float = 0.03):
        super().__init__(use_proto_loss=False)
        self.sinkhorn_tau = sinkhorn_tau
        self.w_bal_clut = w_bal_clut

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], model: ThermEvidNet) -> Dict[str, torch.Tensor]:
        logs = super().forward(out, batch, model)
        total = logs["total"]

        pos_mask = batch["reg_mask"]  # (B, max_objs)
        cold_bg = ((batch["hm"] < 0.05) & (batch["box_mask"] < 0.5)).float()
        clut_idx = mine_hard_thermal_clutter(out["scr_s4"], batch["box_mask"], top_m=8)
        clut_valid = (_gather_feat(batch["box_mask"], clut_idx).squeeze(-1) < 0.5).float()

        # 1. Human prototypes: Sinkhorn balanced assignment across all valid victims in batch
        pos_s_all = _gather_feat(out["pos_sims"], batch["ind"])  # (B, max_objs, K_p)
        v_valid = pos_mask > 0.5
        if v_valid.sum() >= 2:
            v_sims = pos_s_all[v_valid]  # (N_v, K_p)
            Q_v = sinkhorn_assign(v_sims, tau=self.sinkhorn_tau, n_iters=3)
            # Pull each victim toward its Sinkhorn-assigned prototype(s)
            l_p_pull = (Q_v * F.relu(0.85 - v_sims)).sum(dim=-1).mean()
            # Push non-assigned prototypes down slightly to encourage specialization
            l_p_spec = ((1.0 - Q_v) * F.relu(v_sims - 0.35)).sum(dim=-1).mean() / max(1, v_sims.size(1) - 1)
        elif v_valid.sum() == 1:
            v_sims = pos_s_all[v_valid]
            l_p_pull = F.relu(0.85 - v_sims.max(dim=-1).values).mean()
            l_p_spec = v_sims.new_tensor(0.0)
        else:
            l_p_pull = total.new_tensor(0.0)
            l_p_spec = total.new_tensor(0.0)

        pos_s_at_c = _gather_feat(out["pos_sims"], clut_idx).max(dim=-1).values
        l_p_push = (F.relu(pos_s_at_c - 0.18) * clut_valid).sum() / clut_valid.sum().clamp_min(1.0)
        max_ps_map = out["pos_sims"].amax(dim=1, keepdim=True)
        l_p_bg = (F.relu(max_ps_map - 0.18) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)

        # 2. Clutter prototypes: Sinkhorn balanced assignment across all mined hard clutter in batch
        clut_s_all = _gather_feat(out["clut_sims"], clut_idx)  # (B, top_m, K_c)
        c_valid = clut_valid > 0.5
        if c_valid.sum() >= 2:
            c_sims = clut_s_all[c_valid]  # (N_c, K_c)
            Q_c = sinkhorn_assign(c_sims, tau=self.sinkhorn_tau, n_iters=3)
            l_q_pull = (Q_c * F.relu(0.85 - c_sims)).sum(dim=-1).mean()
            l_q_spec = ((1.0 - Q_c) * F.relu(c_sims - 0.35)).sum(dim=-1).mean() / max(1, c_sims.size(1) - 1)
        else:
            l_q_pull = total.new_tensor(0.0)
            l_q_spec = total.new_tensor(0.0)

        # Keep clutter prototypes orthogonal to real victims & cold background
        clut_s_at_v = _gather_feat(out["clut_sims"], batch["ind"]).max(dim=-1).values
        l_q_vic = (F.relu(clut_s_at_v - 0.18) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
        max_qs_map = out["clut_sims"].amax(dim=1, keepdim=True)
        l_q_bg = (F.relu(max_qs_map - 0.20) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)

        # Prototype pairwise orthogonality
        pn = F.normalize(model.pos_prototypes, dim=-1)
        gram_p = pn @ pn.t()
        l_div_p = ((gram_p - torch.eye(gram_p.size(0), device=gram_p.device)) ** 2).mean()
        qn = F.normalize(model.clutter_prototypes, dim=-1)
        gram_q = qn @ qn.t()
        l_div_q = ((gram_q - torch.eye(gram_q.size(0), device=gram_q.device)) ** 2).mean()

        l_proto = (
            l_p_pull
            + 0.20 * l_p_spec
            + 0.25 * l_p_push
            + 0.30 * l_p_bg
            + 0.60 * l_q_pull
            + 0.15 * l_q_spec
            + 0.25 * l_q_vic
            + 0.25 * l_q_bg
            + 0.50 * (l_div_p + l_div_q)
        )
        total = total + self.w_bal_clut * l_proto
        logs["proto_balanced"] = l_proto.detach()
        logs["total"] = total
        return logs


@torch.no_grad()
def measure_prototype_utilization(model: ThermEvidNet, records, device: torch.device) -> Dict:
    """Measure argmax prototype activation distribution & normalized Shannon entropy over test victims."""
    ds = ThermalSARDataset(records, augment=False)
    pos_counts = np.zeros(model.n_pos_protos, dtype=np.int64)
    clut_counts = np.zeros(model.n_clutter_protos, dtype=np.int64)
    pos_max_scores = []
    clut_max_scores = []

    for i in range(len(ds)):
        item = ds[i]
        rec = records[i]
        x = item["image"].unsqueeze(0).to(device)
        out = model(x)
        ps = out["pos_sims"][0].cpu().numpy()
        for bx1, by1, bx2, by2 in rec["boxes"]:
            gx = int(np.clip(round(0.5 * (bx1 + bx2)) // 4, 0, ps.shape[2] - 1))
            gy = int(np.clip(round(0.5 * (by1 + by2)) // 4, 0, ps.shape[1] - 1))
            k = int(np.argmax(ps[:, gy, gx]))
            pos_counts[k] += 1
            pos_max_scores.append(float(ps[k, gy, gx]))

        cs = out["clut_sims"][0].cpu().numpy()
        bm = item["box_mask"].unsqueeze(0).to(device)
        c_idx = mine_hard_thermal_clutter(out["scr_s4"], bm, top_m=8)[0].cpu().numpy()
        for flat_i in c_idx:
            gy, gx = int(flat_i // cs.shape[2]), int(flat_i % cs.shape[2])
            k = int(np.argmax(cs[:, gy, gx]))
            clut_counts[k] += 1
            clut_max_scores.append(float(cs[k, gy, gx]))

    def _entropy_norm(cnts: np.ndarray) -> float:
        p = cnts / max(1, cnts.sum())
        p = p[p > 0]
        return float(-(p * np.log(p)).sum() / np.log(len(cnts)))

    return {
        "pos_counts": pos_counts.tolist(),
        "pos_active_ge1pct": int((pos_counts >= 0.01 * max(1, pos_counts.sum())).sum()),
        "pos_norm_entropy": _entropy_norm(pos_counts),
        "pos_mean_max_cos": float(np.mean(pos_max_scores)) if pos_max_scores else 0.0,
        "clut_counts": clut_counts.tolist(),
        "clut_active_ge1pct": int((clut_counts >= 0.01 * max(1, clut_counts.sum())).sum()),
        "clut_norm_entropy": _entropy_norm(clut_counts),
        "clut_mean_max_cos": float(np.mean(clut_max_scores)) if clut_max_scores else 0.0,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = 42
    epochs = 12
    batch_size = 12
    lr = 3e-4

    set_seed(seed)
    device = get_device()
    tr_recs = load_hituav_records("train")
    va_recs = load_hituav_records("val")
    te_recs = load_hituav_records("test")
    ext_recs = load_airesq_records("all")

    model = ThermEvidNet(backbone_name="resnet18.a1_in1k", pretrained=True).to(device)
    ckpt_path = OUT_DIR / "best_fp16.pt"
    metrics_path = OUT_DIR / "metrics.json"

    if metrics_path.exists() and ckpt_path.exists():
        print(f"[SKIP] Balanced-proto training already complete at {OUT_DIR}", flush=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
        model = model.to(device).eval()
    else:
        tr_ds = ThermalSARDataset(tr_recs, augment=True)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
        criterion = SinkhornBalancedThermEvidLoss(sinkhorn_tau=0.07, w_bal_clut=0.03)
        n_params = sum(p.numel() for p in model.parameters())

        fast_params, base_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (n in THERMEVID_FAST_EXACT_NAMES) or n.endswith(".bias"):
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
        t0 = time.time()

        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_steps = 0
            for batch in tr_loader:
                batch_d = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                out = model(batch_d["image"])
                loss = criterion(out, batch_d, model)["total"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_steps += 1
            scheduler.step()

            if ep in (1, 2, 4, 6, 8, 9, 10, 11, 12):
                va_preds = run_inference(model, va_recs, device, batch_size=batch_size)
                va_met = evaluate_predictions(va_preds, va_recs)
                history.append({"epoch": ep, "train_loss": ep_loss / max(1, n_steps), "val_AP50": va_met["AP50"], "val_NWD_AP50": va_met["NWD_AP50"]})
                if va_met["AP50"] > best_val_ap50:
                    best_val_ap50 = va_met["AP50"]
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"[hituav|thermevid_balanced_proto|s42] ep {ep:02d}/{epochs} "
                    f"loss={ep_loss/max(1,n_steps):.3f} val_AP50={va_met['AP50']:.4f} "
                    f"val_NWD={va_met['NWD_AP50']:.4f} best={best_val_ap50:.4f}@e{best_epoch}",
                    flush=True,
                )

        train_secs = time.time() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        compact = {k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()}
        torch.save({"model": compact, "epoch": best_epoch, "val_AP50": best_val_ap50}, ckpt_path)

        va_preds = run_inference(model, va_recs, device, batch_size=batch_size)
        va_met = evaluate_predictions(va_preds, va_recs)
        op_thr = float(np.clip(va_met["best_thresh_50"], 0.15, 0.70))

        te_preds = run_inference(model, te_recs, device, batch_size=batch_size)
        te_met = evaluate_predictions(te_preds, te_recs, op_thresh=op_thr)

        ext_preds = run_inference(model, ext_recs, device, batch_size=batch_size)
        ext_met = evaluate_predictions(ext_preds, ext_recs, op_thresh=op_thr)
        subgroups = evaluate_hituav_subgroups(te_preds, te_recs)
        latency_ms = measure_latency_ms(model, device)

        res = {
            "dataset": "hituav",
            "model_type": "thermevid_balanced_proto",
            "backbone": "resnet18.a1_in1k",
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
            "airesq_all_zeroshot": ext_met,
            "subgroups": subgroups,
            "history": history,
            "learned_weights": [float(v) for v in model.get_evidence_weights().detach().cpu().tolist()],
            "learned_bias": float(model.bias.detach().cpu().item()),
        }
        with open(metrics_path, "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"DONE [balanced_proto] TEST AP50={te_met['AP50']:.4f} NWD={te_met['NWD_AP50']:.4f} "
            f"FPPI={te_met['FPPI_empty']:.3f} | EXT AIResQ NWD={ext_met['NWD_AP50']:.4f}",
            flush=True,
        )

    # Compare prototype utilization: Baseline (locked s42) vs Sinkhorn-Balanced (s42)
    base_model = ThermEvidNet(backbone_name="resnet18.a1_in1k", pretrained=False).to(device)
    base_sd = torch.load(ROOT / "experiments" / "hituav_thermevid_s42" / "best_fp16.pt", map_location="cpu", weights_only=True)["model"]
    base_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in base_sd.items()})
    base_model.eval()

    util_base = measure_prototype_utilization(base_model, te_recs, device)
    util_bal = measure_prototype_utilization(model, te_recs, device)

    protos_bal = retrieve_prototype_patches(model, tr_recs, device, max_scan=400)
    with open(EVID / "prototypes_hituav_balanced.json", "w") as f:
        json.dump(protos_bal, f)

    xai_bal = evaluate_xai_suite(model, None, None, te_recs, device, max_images=120)
    diag = {
        "baseline_s42_utilization": util_base,
        "balanced_s42_utilization": util_bal,
        "balanced_pos_top_cos": [round(float(x["score"]), 4) for x in protos_bal["pos_prototypes"]],
        "balanced_clut_top_cos": [round(float(x["score"]), 4) for x in protos_bal["clutter_prototypes"]],
        "balanced_xai_summary": {k: v for k, v in xai_bal.items() if k != "per_image"},
    }
    with open(EVID / "balanced_proto_diagnostic.json", "w") as f:
        json.dump(diag, f, indent=2)
    print(f"Baseline pos active={util_base['pos_active_ge1pct']}/8 H={util_base['pos_norm_entropy']:.3f}, "
          f"clut active={util_base['clut_active_ge1pct']}/8 H={util_base['clut_norm_entropy']:.3f}", flush=True)
    print(f"Balanced pos active={util_bal['pos_active_ge1pct']}/8 H={util_bal['pos_norm_entropy']:.3f}, "
          f"clut active={util_bal['clut_active_ge1pct']}/8 H={util_bal['clut_norm_entropy']:.3f}", flush=True)
    print(f"Balanced POS top cos: {diag['balanced_pos_top_cos']}", flush=True)
    print(f"Balanced CLUT top cos: {diag['balanced_clut_top_cos']}", flush=True)


if __name__ == "__main__":
    main()
