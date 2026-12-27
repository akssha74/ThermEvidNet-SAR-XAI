import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import load_hituav_records, load_airesq_records, ThermalSARDataset, STRIDE, FEAT_H, FEAT_W
from models import ThermEvidNet
from metrics import decode_detections, evaluate_predictions, box_iou_matrix


ROOT = Path(__file__).resolve().parents[1]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_thermevid(ckpt_path: Path, device: torch.device) -> ThermEvidNet:
    model = ThermEvidNet(backbone_name="resnet18.a1_in1k", pretrained=False).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval()
    return model


@torch.no_grad()
def infer_with_alpha(
    model: ThermEvidNet,
    records: List[Dict],
    device: torch.device,
    alpha: Tuple[float, float, float, float],
    batch_size: int = 16,
) -> List[Dict]:
    ds = ThermalSARDataset(records, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = []
    for batch in loader:
        x = batch["image"].to(device)
        out = model(x, intervention_alpha=alpha)
        preds.extend(decode_detections(out["probs"], out["wh"], out["off"], score_thresh=0.05))
    return preds


def count_vehicle_fps(preds: List[Dict], records: List[Dict], op_thresh: float) -> Dict:
    """Count false positives falling inside unseen annotated vehicle confounder boxes (Car/Bicycle/OtherVehicle)."""
    total_fps = 0
    vehicle_fps = 0
    vehicle_imgs_with_fp = 0
    n_imgs_with_vehicles = 0
    n_total_vehicles = 0
    for pred, rec in zip(preds, records):
        cboxes = np.array(rec.get("confounder_boxes", []), dtype=np.float32).reshape(-1, 4)
        gboxes = np.array(rec.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        if len(cboxes) > 0:
            n_imgs_with_vehicles += 1
            n_total_vehicles += len(cboxes)
        pboxes = pred["boxes"]
        pscores = pred["scores"]
        keep = pscores >= op_thresh
        pboxes = pboxes[keep]
        if len(pboxes) == 0:
            continue
        # Match against GT victims first (IoU >= 0.5) so only genuine FPs are counted
        is_tp = np.zeros(len(pboxes), dtype=bool)
        if len(gboxes) > 0:
            iou_gt = box_iou_matrix(pboxes, gboxes)
            used = set()
            for pi in range(len(pboxes)):
                j = int(np.argmax(iou_gt[pi]))
                if iou_gt[pi, j] >= 0.5 and j not in used:
                    is_tp[pi] = True
                    used.add(j)
        fp_boxes = pboxes[~is_tp]
        total_fps += len(fp_boxes)
        if len(fp_boxes) > 0 and len(cboxes) > 0:
            cx = 0.5 * (fp_boxes[:, 0] + fp_boxes[:, 2])
            cy = 0.5 * (fp_boxes[:, 1] + fp_boxes[:, 3])
            in_veh = (
                (cx[:, None] >= cboxes[None, :, 0])
                & (cx[:, None] <= cboxes[None, :, 2])
                & (cy[:, None] >= cboxes[None, :, 1])
                & (cy[:, None] <= cboxes[None, :, 3])
            ).any(axis=1)
            n_vfp = int(in_veh.sum())
            vehicle_fps += n_vfp
            if n_vfp > 0:
                vehicle_imgs_with_fp += 1
    return {
        "total_fps_at_op": int(total_fps),
        "vehicle_fps_at_op": int(vehicle_fps),
        "vehicle_fp_per_100_vehicles": round(100.0 * vehicle_fps / max(1, n_total_vehicles), 3),
        "vehicle_imgs_with_fp": int(vehicle_imgs_with_fp),
        "n_imgs_with_vehicles": int(n_imgs_with_vehicles),
        "n_total_vehicles": int(n_total_vehicles),
    }


@torch.no_grad()
def physical_channel_profile(model: ThermEvidNet, records: List[Dict], device: torch.device) -> Dict:
    """Measure mean E_hot, E_shape, E_ctx, E_veto and signed log-odds phi_k across 4 physical region types."""
    ds = ThermalSARDataset(records, augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    buckets = {
        k: {m: [] for m in ("e_hot", "e_shape", "e_ctx", "e_veto", "phi_hot", "phi_shape", "phi_ctx", "phi_veto", "prob")}
        for k in ("true_victim", "unseen_vehicle", "hot_clutter", "cold_bg")
    }

    offset_idx = 0
    for batch in loader:
        x = batch["image"].to(device)
        out = model(x)
        B = x.size(0)
        maps = {
            m: out[m].detach().cpu().numpy()[:, 0]
            for m in ("e_hot", "e_shape", "e_ctx", "e_veto", "phi_hot", "phi_shape", "phi_ctx", "phi_veto")
        }
        maps["prob"] = out["probs"].detach().cpu().numpy()[:, 0]
        scr_max = out["scr_s4"].detach().cpu().numpy().max(axis=1)  # (B, H', W')

        for bi in range(B):
            rec = records[offset_idx + bi]
            vic_mask = np.zeros((FEAT_H, FEAT_W), dtype=bool)
            veh_mask = np.zeros((FEAT_H, FEAT_W), dtype=bool)

            for box in rec.get("boxes", []):
                cx = int(np.clip(0.5 * (box[0] + box[2]) / STRIDE, 0, FEAT_W - 1))
                cy = int(np.clip(0.5 * (box[1] + box[3]) / STRIDE, 0, FEAT_H - 1))
                for m in buckets["true_victim"]:
                    buckets["true_victim"][m].append(float(maps[m][bi, cy, cx]))
                x1 = max(0, int(box[0] / STRIDE) - 2)
                y1 = max(0, int(box[1] / STRIDE) - 2)
                x2 = min(FEAT_W, int(box[2] / STRIDE) + 3)
                y2 = min(FEAT_H, int(box[3] / STRIDE) + 3)
                vic_mask[y1:y2, x1:x2] = True

            for box in rec.get("confounder_boxes", []):
                x1 = max(0, int(box[0] / STRIDE))
                y1 = max(0, int(box[1] / STRIDE))
                x2 = min(FEAT_W, max(x1 + 1, int(box[2] / STRIDE) + 1))
                y2 = min(FEAT_H, max(y1 + 1, int(box[3] / STRIDE) + 1))
                veh_mask[y1:y2, x1:x2] = True
                # Evaluate at the thermal peak inside the unseen vehicle box (not overlapping a victim)
                sub_scr = scr_max[bi, y1:y2, x1:x2].copy()
                sub_vic = vic_mask[y1:y2, x1:x2]
                if sub_vic.all():
                    continue
                sub_scr[sub_vic] = -1e4
                ly, lx = np.unravel_index(int(np.argmax(sub_scr)), sub_scr.shape)
                gy, gx = y1 + ly, x1 + lx
                for m in buckets["unseen_vehicle"]:
                    buckets["unseen_vehicle"][m].append(float(maps[m][bi, gy, gx]))

            # Hot clutter & cold background (sampled per frame so counts stay balanced)
            hot_m = (scr_max[bi] > 0.12) & (~vic_mask) & (~veh_mask)
            cold_m = (scr_max[bi] < 0.03) & (~vic_mask) & (~veh_mask)
            if hot_m.any():
                for m in buckets["hot_clutter"]:
                    buckets["hot_clutter"][m].append(float(maps[m][bi][hot_m].mean()))
            if cold_m.any():
                for m in buckets["cold_bg"]:
                    buckets["cold_bg"][m].append(float(maps[m][bi][cold_m].mean()))

        offset_idx += B

    summary = {}
    for k, md in buckets.items():
        summary[k] = {
            "n_samples": len(md["e_hot"]),
            **{m: round(float(np.mean(v)), 4) if v else None for m, v in md.items()},
        }
    return summary


def main():
    device = get_device()
    h_te = load_hituav_records("test")
    a_te = load_airesq_records("test")
    a_all = load_airesq_records("all")

    h_met = json.load(open(ROOT / "experiments/hituav_thermevid_s42/metrics.json"))
    a_met = json.load(open(ROOT / "experiments/airesq_thermevid_s42/metrics.json"))
    h_op = float(h_met["op_thresh_from_val"])
    a_op = float(a_met["op_thresh_from_val"])

    m_hit = load_thermevid(ROOT / "experiments/hituav_thermevid_s42/best_fp16.pt", device)
    m_air = load_thermevid(ROOT / "experiments/airesq_thermevid_s42/best_fp16.pt", device)

    results = {}

    # 1. Inference-time Causal 4-Channel Counterfactual Ablation
    configs = [
        ("full", (1.0, 1.0, 1.0, 1.0)),
        ("zero_hot", (0.0, 1.0, 1.0, 1.0)),
        ("zero_shape", (1.0, 0.0, 1.0, 1.0)),
        ("zero_ctx", (1.0, 1.0, 0.0, 1.0)),
        ("zero_veto", (1.0, 1.0, 1.0, 0.0)),
        ("only_hot", (1.0, 0.0, 0.0, 0.0)),
        ("only_shape", (0.0, 1.0, 0.0, 0.0)),
        ("only_ctx", (0.0, 0.0, 1.0, 0.0)),
    ]
    results["causal_channel_ablation"] = {"hituav": {}, "airesq": {}}
    for name, alpha in configs:
        ph = infer_with_alpha(m_hit, h_te, device, alpha)
        mh = evaluate_predictions(ph, h_te, op_thresh=h_op)
        vh = count_vehicle_fps(ph, h_te, h_op)
        results["causal_channel_ablation"]["hituav"][name] = {
            "alpha": list(alpha),
            "AP50": round(mh["AP50"], 4),
            "NWD_AP50": round(mh["NWD_AP50"], 4),
            "op_F1_50": round(mh["op_F1_50"], 4),
            "op_P_50": round(mh["op_P_50"], 4),
            "op_R_50": round(mh["op_R_50"], 4),
            "FPPI_empty": round(mh["FPPI_empty"], 4),
            "vehicle_fps_at_op": vh["vehicle_fps_at_op"],
        }

        pa = infer_with_alpha(m_air, a_te, device, alpha)
        ma = evaluate_predictions(pa, a_te, op_thresh=a_op)
        results["causal_channel_ablation"]["airesq"][name] = {
            "alpha": list(alpha),
            "AP50": round(ma["AP50"], 4),
            "NWD_AP50": round(ma["NWD_AP50"], 4),
            "op_F1_50": round(ma["op_F1_50"], 4),
            "op_P_50": round(ma["op_P_50"], 4),
            "op_R_50": round(ma["op_R_50"], 4),
            "FPPI_empty": round(ma["FPPI_empty"], 4),
        }
        print(
            f"[CAUSAL {name:10s}] HIT-UAV AP50={mh['AP50']:.4f} F1={mh['op_F1_50']:.4f} "
            f"FPPI={mh['FPPI_empty']:.3f} vehFP={vh['vehicle_fps_at_op']} | "
            f"AIResQ AP50={ma['AP50']:.4f} NWD={ma['NWD_AP50']:.4f}",
            flush=True,
        )

    # 2. Physical 4-Channel Evidence Profile (True Victim vs Unseen Vehicle vs Hot Clutter vs Cold BG)
    results["physical_profile_hituav"] = physical_channel_profile(m_hit, h_te, device)
    results["physical_profile_airesq"] = physical_channel_profile(m_air, a_te, device)
    print("\n[PHYSICAL PROFILE HIT-UAV]", json.dumps(results["physical_profile_hituav"], indent=2), flush=True)

    # 3. Unseen Vehicle Suppression & Cross-Domain Zero-Shot Operator Veto Sweep
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    results["veto_sweep_hituav_indomain"] = []
    results["veto_sweep_hituav_to_airesq_zs"] = []
    results["veto_sweep_airesq_to_hituav_zs"] = []

    for av in alphas:
        # In-domain HIT-UAV (with vehicle FP counts!)
        p1 = infer_with_alpha(m_hit, h_te, device, (1.0, 1.0, 1.0, av))
        m1 = evaluate_predictions(p1, h_te, op_thresh=h_op)
        v1 = count_vehicle_fps(p1, h_te, h_op)
        results["veto_sweep_hituav_indomain"].append({
            "alpha_veto": av,
            "AP50": round(m1["AP50"], 4),
            "op_F1_50": round(m1["op_F1_50"], 4),
            "op_P_50": round(m1["op_P_50"], 4),
            "op_R_50": round(m1["op_R_50"], 4),
            "FPPI_empty": round(m1["FPPI_empty"], 4),
            **v1,
        })

        # Zero-shot HIT-UAV -> AIResQ (all 1,988 frames)
        p2 = infer_with_alpha(m_hit, a_all, device, (1.0, 1.0, 1.0, av))
        m2 = evaluate_predictions(p2, a_all, op_thresh=h_op)
        results["veto_sweep_hituav_to_airesq_zs"].append({
            "alpha_veto": av,
            "AP50": round(m2["AP50"], 4),
            "NWD_AP50": round(m2["NWD_AP50"], 4),
            "op_F1_50": round(m2["op_F1_50"], 4),
            "op_P_50": round(m2["op_P_50"], 4),
            "op_R_50": round(m2["op_R_50"], 4),
            "FPPI_empty": round(m2["FPPI_empty"], 4),
        })

        # Zero-shot AIResQ -> HIT-UAV (test 579 frames, with vehicle FPs!)
        p3 = infer_with_alpha(m_air, h_te, device, (1.0, 1.0, 1.0, av))
        m3 = evaluate_predictions(p3, h_te, op_thresh=a_op)
        v3 = count_vehicle_fps(p3, h_te, a_op)
        results["veto_sweep_airesq_to_hituav_zs"].append({
            "alpha_veto": av,
            "AP50": round(m3["AP50"], 4),
            "NWD_AP50": round(m3["NWD_AP50"], 4),
            "op_F1_50": round(m3["op_F1_50"], 4),
            "op_P_50": round(m3["op_P_50"], 4),
            "op_R_50": round(m3["op_R_50"], 4),
            "FPPI_empty": round(m3["FPPI_empty"], 4),
            **v3,
        })
        print(
            f"[VETO a={av:.1f}] HIT vehFP={v1['vehicle_fps_at_op']} FPPI={m1['FPPI_empty']:.3f} F1={m1['op_F1_50']:.4f} | "
            f"H->A ZS AP50={m2['AP50']:.4f} P={m2['op_P_50']:.3f} FPPI={m2['FPPI_empty']:.3f} | "
            f"A->H ZS AP50={m3['AP50']:.4f} vehFP={v3['vehicle_fps_at_op']} FPPI={m3['FPPI_empty']:.3f}",
            flush=True,
        )

    out_file = ROOT / "evidence/causal_intervention.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_file}", flush=True)


if __name__ == "__main__":
    main()
