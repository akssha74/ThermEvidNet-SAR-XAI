"""Compute exact COCO AP@50:95 and AP@75 across all locked Table 1 & Table 2 checkpoints."""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import load_hituav_records, load_airesq_records
from metrics import box_iou_matrix, compute_ap_from_matches
from train import build_model, get_device, run_inference

EXP_ROOT = Path(__file__).resolve().parents[1] / "experiments"
OUT_PATH = Path(__file__).resolve().parents[1] / "evidence" / "map50_95_existing.json"

IOU_THRS = [round(0.50 + 0.05 * i, 2) for i in range(10)]

TARGET_RUNS = [
    # Core ResNet-18 HIT-UAV
    "hituav_centerdet_bb_s42", "hituav_centerdet_bb_s43", "hituav_centerdet_bb_s44",
    "hituav_centerdet_bb_giou_s42", "hituav_blackbox_attn_s42", "hituav_monoproto_s42",
    "hituav_thermevid_s42", "hituav_thermevid_s43", "hituav_thermevid_s44",
    # Core ResNet-18 AIResQ
    "airesq_centerdet_bb_s42", "airesq_centerdet_bb_s43", "airesq_centerdet_bb_s44",
    "airesq_centerdet_bb_giou_s42", "airesq_blackbox_attn_s42", "airesq_monoproto_s42",
    "airesq_thermevid_s42", "airesq_thermevid_s43", "airesq_thermevid_s44",
    # Table 2 Backbones & Modern Proxies (HIT-UAV)
    "hituav_centerdet_bb_pvt_v2_b0_s42", "hituav_thermevid_pvt_v2_b0_s42",
    "hituav_hybrid_detr_pvt_v2_b1_s42", "hituav_hybrid_detr_pvt_v2_b1_s43", "hituav_hybrid_detr_pvt_v2_b1_s44",
    "hituav_thermevid_pvt_v2_b1_s42", "hituav_thermevid_pvt_v2_b1_s43", "hituav_thermevid_pvt_v2_b1_s44",
    "hituav_panet_det_convnext_tiny_s42", "hituav_thermevid_convnext_tiny_s42",
    # Table 2 Backbones & Modern Proxies (AIResQ)
    "airesq_centerdet_bb_pvt_v2_b0_s42", "airesq_thermevid_pvt_v2_b0_s42",
    "airesq_hybrid_detr_pvt_v2_b1_s42", "airesq_hybrid_detr_pvt_v2_b1_s43", "airesq_hybrid_detr_pvt_v2_b1_s44",
    "airesq_thermevid_pvt_v2_b1_s42", "airesq_thermevid_pvt_v2_b1_s43", "airesq_thermevid_pvt_v2_b1_s44",
    "airesq_panet_det_convnext_tiny_s42", "airesq_thermevid_convnext_tiny_s42",
]


def compute_coco_map50_95(preds: List[Dict[str, np.ndarray]], records: List[Dict]) -> Dict[str, float]:
    """Compute all-point AP at each IoU in 0.50:0.05:0.95 and return AP50, AP75, AP50_95."""
    n_gt = sum(len(r["boxes"]) for r in records)
    all_scores: List[float] = []
    tps_by_thr: Dict[float, List[float]] = {t: [] for t in IOU_THRS}

    for pred, rec in zip(preds, records):
        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        g_boxes = np.array(rec["boxes"], dtype=np.float32).reshape(-1, 4)
        if len(p_boxes) == 0:
            continue
        order = np.argsort(-p_scores)
        p_boxes = p_boxes[order]
        p_scores = p_scores[order]
        iou_m = box_iou_matrix(p_boxes, g_boxes) if len(g_boxes) > 0 else None

        matched_by_thr = {t: set() for t in IOU_THRS}
        for i in range(len(p_boxes)):
            all_scores.append(float(p_scores[i]))
            if len(g_boxes) == 0:
                for t in IOU_THRS:
                    tps_by_thr[t].append(0.0)
                continue
            j_best = int(np.argmax(iou_m[i]))
            best_iou = float(iou_m[i, j_best])
            for t in IOU_THRS:
                if best_iou >= t and j_best not in matched_by_thr[t]:
                    tps_by_thr[t].append(1.0)
                    matched_by_thr[t].add(j_best)
                else:
                    tps_by_thr[t].append(0.0)

    scores_arr = np.array(all_scores, dtype=np.float32)
    aps = {}
    for t in IOU_THRS:
        ap_t, _, _, _, _ = compute_ap_from_matches(scores_arr, np.array(tps_by_thr[t], dtype=np.float32), n_gt)
        aps[f"AP{int(round(t * 100))}"] = round(float(ap_t), 4)
    ap50_95 = float(np.mean(list(aps.values())))
    return {
        "AP50": aps["AP50"],
        "AP75": aps["AP75"],
        "AP50_95": round(ap50_95, 4),
        "per_iou": aps,
    }


def main():
    t0 = time.time()
    dev = get_device()
    hituav_test = load_hituav_records("test")
    airesq_test = load_airesq_records("test")
    airesq_all = load_airesq_records("all")

    results = {}
    avail_runs = [r for r in TARGET_RUNS if (EXP_ROOT / r / "best_fp16.pt").exists()]
    print(f"Found {len(avail_runs)} checkpoints with saved weights: {avail_runs}", flush=True)
    for idx, run_id in enumerate(avail_runs, 1):
        rdir = EXP_ROOT / run_id
        meta = json.loads((rdir / "metrics.json").read_text())
        model_type = meta["model_type"]
        backbone = meta["backbone"]
        dataset = meta["dataset"]

        model = build_model(model_type, backbone=backbone, pretrained=False)
        ck = torch.load(rdir / "best_fp16.pt", map_location="cpu", weights_only=True)
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()})
        model = model.to(dev).eval()

        id_recs = hituav_test if dataset == "hituav" else airesq_test
        zs_recs = airesq_all if dataset == "hituav" else hituav_test

        id_preds = run_inference(model, id_recs, dev, batch_size=16)
        id_map = compute_coco_map50_95(id_preds, id_recs)
        diff = abs(id_map["AP50"] - float(meta["test"]["AP50"]))
        assert diff < 5e-3, f"AP50 mismatch on {run_id}: {id_map['AP50']} vs {meta['test']['AP50']}"

        zs_preds = run_inference(model, zs_recs, dev, batch_size=16)
        zs_map = compute_coco_map50_95(zs_preds, zs_recs)

        results[run_id] = {
            "dataset": dataset,
            "model_type": model_type,
            "backbone": backbone,
            "seed": meta["seed"],
            "in_domain": id_map,
            "zero_shot": zs_map,
        }
        print(
            f"[{idx:02d}/{len(TARGET_RUNS)}] {run_id:38s} | "
            f"ID AP50={id_map['AP50']*100:5.2f} AP50:95={id_map['AP50_95']*100:5.2f} AP75={id_map['AP75']*100:5.2f} | "
            f"ZS AP50:95={zs_map['AP50_95']*100:5.2f}",
            flush=True,
        )

    # Aggregate 3-seed means/stds
    groups = {}
    for rid, r in results.items():
        key = f"{r['dataset']}__{r['model_type']}__{r['backbone']}"
        groups.setdefault(key, []).append(r)

    summary = {}
    for key, items in groups.items():
        id_50_95 = [x["in_domain"]["AP50_95"] * 100 for x in items]
        id_75 = [x["in_domain"]["AP75"] * 100 for x in items]
        zs_50_95 = [x["zero_shot"]["AP50_95"] * 100 for x in items]
        summary[key] = {
            "n_seeds": len(items),
            "seeds": [x["seed"] for x in items],
            "id_AP50_95_mean": round(float(np.mean(id_50_95)), 2),
            "id_AP50_95_std": round(float(np.std(id_50_95, ddof=1)), 2) if len(items) > 1 else 0.0,
            "id_AP75_mean": round(float(np.mean(id_75)), 2),
            "zs_AP50_95_mean": round(float(np.mean(zs_50_95)), 2),
            "zs_AP50_95_std": round(float(np.std(zs_50_95, ddof=1)), 2) if len(items) > 1 else 0.0,
        }

    OUT_PATH.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "runs": results, "summary": summary}, indent=2))
    print(f"\nSaved {OUT_PATH} in {time.time() - t0:.1f}s")
    print("\n=== SUMMARY (AP50:95 %) ===")
    for k, v in sorted(summary.items()):
        print(f"{k:52s} (n={v['n_seeds']}): ID={v['id_AP50_95_mean']:5.2f} +/- {v['id_AP50_95_std']:4.2f} | ZS={v['zs_AP50_95_mean']:5.2f}")


if __name__ == "__main__":
    main()
