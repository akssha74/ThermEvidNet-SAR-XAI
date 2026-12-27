import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from datasets import IMG_H, IMG_W, STRIDE


def decode_detections(
    probs: torch.Tensor,
    wh: torch.Tensor,
    off: torch.Tensor,
    top_k: int = 60,
    score_thresh: float = 0.05,
    nms_kernel: int = 3,
) -> List[Dict[str, np.ndarray]]:
    """Decode stride-4 heatmaps into pixel-space bounding boxes [x1, y1, x2, y2], scores, grid_xy."""
    B, _, H, W = probs.shape
    pad = nms_kernel // 2
    hmax = F.max_pool2d(probs, kernel_size=nms_kernel, stride=1, padding=pad)
    keep = (hmax == probs).float()
    peaks = probs * keep

    results = []
    for b in range(B):
        flat = peaks[b, 0].reshape(-1)
        k = min(top_k, flat.numel())
        scores, inds = torch.topk(flat, k=k)
        valid = scores >= score_thresh
        scores = scores[valid]
        inds = inds[valid]
        if scores.numel() == 0:
            results.append({
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "grid_xy": np.zeros((0, 2), dtype=np.int64),
            })
            continue
        iy = inds // W
        ix = inds % W
        bw = wh[b, 0, iy, ix] * STRIDE
        bh = wh[b, 1, iy, ix] * STRIDE
        ox = off[b, 0, iy, ix]
        oy = off[b, 1, iy, ix]
        cx = (ix.float() + ox) * STRIDE
        cy = (iy.float() + oy) * STRIDE
        x1 = (cx - 0.5 * bw).clamp(0.0, IMG_W)
        y1 = (cy - 0.5 * bh).clamp(0.0, IMG_H)
        x2 = (cx + 0.5 * bw).clamp(0.0, IMG_W)
        y2 = (cy + 0.5 * bh).clamp(0.0, IMG_H)
        boxes = torch.stack([x1, y1, x2, y2], dim=-1).cpu().numpy()
        gxy = torch.stack([ix, iy], dim=-1).cpu().numpy()
        results.append({
            "boxes": boxes,
            "scores": scores.cpu().numpy(),
            "grid_xy": gxy,
        })
    return results


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    a2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-6)


def box_nwd_matrix(boxes1: np.ndarray, boxes2: np.ndarray, const_c: float = 12.8) -> np.ndarray:
    """Normalized Wasserstein Distance similarity in pixel space (C=12.8 px standard for tiny UAV IR)."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    cx1 = 0.5 * (boxes1[:, 0] + boxes1[:, 2])
    cy1 = 0.5 * (boxes1[:, 1] + boxes1[:, 3])
    w1 = np.maximum(1.0, boxes1[:, 2] - boxes1[:, 0])
    h1 = np.maximum(1.0, boxes1[:, 3] - boxes1[:, 1])

    cx2 = 0.5 * (boxes2[:, 0] + boxes2[:, 2])
    cy2 = 0.5 * (boxes2[:, 1] + boxes2[:, 3])
    w2 = np.maximum(1.0, boxes2[:, 2] - boxes2[:, 0])
    h2 = np.maximum(1.0, boxes2[:, 3] - boxes2[:, 1])

    w2_sq = (
        (cx1[:, None] - cx2[None, :]) ** 2
        + (cy1[:, None] - cy2[None, :]) ** 2
        + 0.25 * (w1[:, None] - w2[None, :]) ** 2
        + 0.25 * (h1[:, None] - h2[None, :]) ** 2
    )
    return np.exp(-np.sqrt(w2_sq + 1e-6) / const_c)


def compute_ap_from_matches(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> Tuple[float, float, float, float, float]:
    """Compute exact all-point interpolated AP, best F1, precision, recall, and optimal threshold."""
    if n_gt == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.5
    if len(scores) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.5
    order = np.argsort(-scores)
    scores = scores[order]
    tp = tp[order]
    fp = 1.0 - tp
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(n_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)

    # All-point interpolation (COCO/VOC2010+)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-6)
    best_i = int(np.argmax(f1))
    return ap, float(f1[best_i]), float(prec[best_i]), float(rec[best_i]), float(scores[best_i])


def compute_ece(scores: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(scores) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = float(len(scores))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (scores >= lo) & (scores <= hi)
        else:
            m = (scores >= lo) & (scores < hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / N) * abs(float(correct[m].mean()) - float(scores[m].mean()))
    return float(ece)


def evaluate_predictions(
    preds: List[Dict[str, np.ndarray]],
    records: List[Dict],
    op_thresh: float = 0.30,
) -> Dict[str, float]:
    """
    Evaluate detection predictions comprehensively:
    - AP@50, AP@25, NWD-AP@50 (tiny-target standard)
    - Best F1, Precision, Recall at IoU>=0.50 and IoU>=0.25
    - FPPI-empty (false positives per empty distractor frame at op_thresh)
    - Calibration ECE (IoU>=0.50 and NWD>=0.50)
    """
    n_gt = sum(len(r["boxes"]) for r in records)
    all_scores = []
    tp_50, tp_25, tp_nwd = [], [], []
    empty_fps = []
    empty_total = 0

    for pred, rec in zip(preds, records):
        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        g_boxes = np.array(rec["boxes"], dtype=np.float32).reshape(-1, 4)

        if len(g_boxes) == 0:
            empty_total += 1
            empty_fps.append(int((p_scores >= op_thresh).sum()))

        if len(p_boxes) == 0:
            continue
        order = np.argsort(-p_scores)
        p_boxes = p_boxes[order]
        p_scores = p_scores[order]

        iou_m = box_iou_matrix(p_boxes, g_boxes)
        nwd_m = box_nwd_matrix(p_boxes, g_boxes)

        matched_50 = set()
        matched_25 = set()
        matched_nwd = set()
        for i in range(len(p_boxes)):
            all_scores.append(float(p_scores[i]))
            if len(g_boxes) == 0:
                tp_50.append(0.0)
                tp_25.append(0.0)
                tp_nwd.append(0.0)
                continue
            # IoU 0.50
            j50 = int(np.argmax(iou_m[i]))
            if iou_m[i, j50] >= 0.50 and j50 not in matched_50:
                tp_50.append(1.0)
                matched_50.add(j50)
            else:
                tp_50.append(0.0)
            # IoU 0.25
            j25 = int(np.argmax(iou_m[i]))
            if iou_m[i, j25] >= 0.25 and j25 not in matched_25:
                tp_25.append(1.0)
                matched_25.add(j25)
            else:
                tp_25.append(0.0)
            # NWD 0.50
            jn = int(np.argmax(nwd_m[i]))
            if nwd_m[i, jn] >= 0.50 and jn not in matched_nwd:
                tp_nwd.append(1.0)
                matched_nwd.add(jn)
            else:
                tp_nwd.append(0.0)

    scores_arr = np.array(all_scores, dtype=np.float32)
    tp50_arr = np.array(tp_50, dtype=np.float32)
    tp25_arr = np.array(tp_25, dtype=np.float32)
    tpnwd_arr = np.array(tp_nwd, dtype=np.float32)

    ap50, f1_50, p50, r50, thr50 = compute_ap_from_matches(scores_arr, tp50_arr, n_gt)
    ap25, f1_25, p25, r25, thr25 = compute_ap_from_matches(scores_arr, tp25_arr, n_gt)
    ap_nwd, f1_nwd, _, _, _ = compute_ap_from_matches(scores_arr, tpnwd_arr, n_gt)

    # ECE on detections above 0.10 confidence
    cal_m = scores_arr >= 0.10
    ece50 = compute_ece(scores_arr[cal_m], tp50_arr[cal_m]) if cal_m.sum() > 0 else 0.0
    ece_nwd = compute_ece(scores_arr[cal_m], tpnwd_arr[cal_m]) if cal_m.sum() > 0 else 0.0

    # Operational precision/recall at op_thresh (IoU>=0.50)
    op_m = scores_arr >= op_thresh
    op_tp = float(tp50_arr[op_m].sum()) if op_m.sum() > 0 else 0.0
    op_fp = float((1.0 - tp50_arr[op_m]).sum()) if op_m.sum() > 0 else 0.0
    op_prec = op_tp / max(op_tp + op_fp, 1e-6)
    op_rec = op_tp / max(float(n_gt), 1e-6)
    op_f1 = 2.0 * op_prec * op_rec / max(op_prec + op_rec, 1e-6)

    return {
        "n_images": len(records),
        "n_gt": n_gt,
        "AP50": ap50,
        "AP25": ap25,
        "NWD_AP50": ap_nwd,
        "F1_50": f1_50,
        "P_50": p50,
        "R_50": r50,
        "best_thresh_50": thr50,
        "F1_25": f1_25,
        "NWD_F1": f1_nwd,
        "op_F1_50": op_f1,
        "op_P_50": op_prec,
        "op_R_50": op_rec,
        "FPPI_empty": float(np.mean(empty_fps)) if empty_total > 0 else 0.0,
        "n_empty_images": empty_total,
        "ECE_50": ece50,
        "ECE_NWD": ece_nwd,
    }
