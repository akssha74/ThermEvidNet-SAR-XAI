"""Zero-retraining multi-frame temporal persistence evaluation on sequential AIResQ 20240722 UAV flights.

AIResQ test frames (date 20240722, n=749) follow DJI_YYYYMMDDHHMMSS_XXXX_T.JPG timestamps at ~0.5 Hz
(2-second intervals). This script segments continuous flight clips (gap <= 10s), estimates inter-frame
camera translation via FFT phase correlation on thermal imagery, associates detections across consecutive
frames via motion-compensated center distance / NWD, and evaluates single-frame vs. temporal-persistence
score fusion (causal online filter using only frames <= t) with zero retraining.
"""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from datasets import load_airesq_records, ThermalSARDataset, IMG_H, IMG_W
from metrics import decode_detections, evaluate_predictions, box_nwd_matrix
from models import ThermEvidNet, HybridDETRDet


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
EVID = ROOT / "evidence"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_timestamp_sec(filename: str) -> float:
    bn = os.path.basename(filename)
    parts = bn.split("_")
    if len(parts) >= 2 and len(parts[1]) >= 14 and parts[1][:14].isdigit():
        dt = datetime.strptime(parts[1][:14], "%Y%m%d%H%M%S")
        return dt.timestamp()
    return 0.0


def segment_flight_clips(records: List[Dict], max_gap_sec: float = 10.0) -> List[List[int]]:
    """Group chronologically sorted records into continuous UAV flight clips."""
    clips: List[List[int]] = []
    cur: List[int] = []
    prev_t = None
    for i, r in enumerate(records):
        t = parse_timestamp_sec(r["filename"])
        if prev_t is None or (0.0 <= t - prev_t <= max_gap_sec):
            cur.append(i)
        else:
            if cur:
                clips.append(cur)
            cur = [i]
        prev_t = t
    if cur:
        clips.append(cur)
    return clips


def estimate_phase_shift(prev_img: np.ndarray, curr_img: np.ndarray, max_shift: int = 120) -> Tuple[float, float]:
    """Estimate global 2D translation (dx, dy) from prev_img to curr_img via windowed FFT phase correlation."""
    # Downsample 2x for speed and robustness against thermal pixel noise
    p = prev_img[::2, ::2].astype(np.float32)
    c = curr_img[::2, ::2].astype(np.float32)
    p = (p - p.mean()) / (p.std() + 1e-6)
    c = (c - c.mean()) / (c.std() + 1e-6)
    h, w = p.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fp = np.fft.rfft2(p * win)
    fc = np.fft.rfft2(c * win)
    cross = fc * np.conj(fp)
    cross /= np.abs(cross) + 1e-8
    corr = np.fft.irfft2(cross, s=(h, w))

    # Peak location (wrapped)
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    dy = float(py if py <= h // 2 else py - h) * 2.0
    dx = float(px if px <= w // 2 else px - w) * 2.0
    if abs(dx) > max_shift or abs(dy) > max_shift:
        return 0.0, 0.0
    return dx, dy


def compute_clip_camera_shifts(records: List[Dict], clips: List[List[int]]) -> Dict[int, Tuple[float, float]]:
    """Precompute global camera shift (dx, dy) from frame t-1 to frame t inside each clip."""
    shifts: Dict[int, Tuple[float, float]] = {}
    for clip in clips:
        prev_arr = None
        for pos, idx in enumerate(clip):
            arr = np.asarray(Image.open(records[idx]["path"]).convert("L"), dtype=np.float32)
            if arr.shape != (IMG_H, IMG_W):
                arr = np.asarray(
                    Image.open(records[idx]["path"]).convert("L").resize((IMG_W, IMG_H), Image.BILINEAR),
                    dtype=np.float32,
                )
            if pos == 0:
                shifts[idx] = (0.0, 0.0)
            else:
                shifts[idx] = estimate_phase_shift(prev_arr, arr)
            prev_arr = arr
    return shifts


def apply_causal_temporal_filter(
    raw_preds: List[Dict],
    clips: List[List[int]],
    shifts: Dict[int, Tuple[float, float]],
    match_radius_px: float = 36.0,
    unmatched_decay: float = 0.75,
    ema_alpha: float = 0.65,
    confirm_bonus: float = 0.0,
) -> Tuple[List[Dict], Dict]:
    """Causal online multi-frame tracker: associates detections with motion-compensated previous tracks.

    - Confirmed detections (matched to an active track from frame t-1 within match_radius_px) receive
      temporal score smoothing (EMA) plus a small persistence confidence boost (clipped to [0, 1]).
    - Isolated single-frame spikes (unmatched on frame t, when t is not the first frame of a clip)
      are attenuated by unmatched_decay, suppressing transient thermal glint / noise false alarms
      while preserving continuous survivor tracks.
    """
    filtered = [None] * len(raw_preds)
    total_dets = 0
    matched_dets = 0
    track_lengths: List[int] = []

    for clip in clips:
        # Active tracks: list of dicts {cx, cy, score, age}
        tracks: List[Dict] = []
        for pos, idx in enumerate(clip):
            pred = raw_preds[idx]
            boxes = pred["boxes"].copy()
            scores = pred["scores"].copy()
            gxy = pred["grid_xy"].copy()
            dx, dy = shifts[idx]

            # Propagate tracks by global camera motion (dx, dy)
            for tr in tracks:
                tr["cx"] += dx
                tr["cy"] += dy

            new_scores = scores.copy()
            next_tracks: List[Dict] = []
            used_tracks = set()

            if len(boxes) > 0:
                cxs = 0.5 * (boxes[:, 0] + boxes[:, 2])
                cys = 0.5 * (boxes[:, 1] + boxes[:, 3])
                # Sort detections by descending raw score for greedy matching
                order = np.argsort(-scores)
                for di in order:
                    cx, cy, sc = float(cxs[di]), float(cys[di]), float(scores[di])
                    total_dets += 1
                    best_ti = -1
                    best_d = match_radius_px
                    for ti, tr in enumerate(tracks):
                        if ti in used_tracks:
                            continue
                        dist = math.hypot(cx - tr["cx"], cy - tr["cy"])
                        if dist <= best_d:
                            best_d = dist
                            best_ti = ti
                    if best_ti >= 0:
                        used_tracks.add(best_ti)
                        tr = tracks[best_ti]
                        age = tr["age"] + 1
                        fused = ema_alpha * sc + (1.0 - ema_alpha) * tr["score"] + confirm_bonus * min(age - 1, 3) / 3.0
                        fused = float(np.clip(fused, 0.0, 0.9999))
                        new_scores[di] = fused
                        next_tracks.append({"cx": cx, "cy": cy, "score": fused, "age": age})
                        matched_dets += 1
                    else:
                        # On frame 0 of a clip, do not penalize initial sighting
                        adj = sc if pos == 0 else sc * unmatched_decay
                        new_scores[di] = float(adj)
                        if sc >= 0.08:
                            next_tracks.append({"cx": cx, "cy": cy, "score": sc, "age": 1})

            for ti, tr in enumerate(tracks):
                if ti not in used_tracks:
                    track_lengths.append(tr["age"])
            tracks = next_tracks

            filtered[idx] = {"boxes": boxes, "scores": new_scores, "grid_xy": gxy}

        for tr in tracks:
            track_lengths.append(tr["age"])

    stats = {
        "n_clips": len(clips),
        "mean_clip_len": float(np.mean([len(c) for c in clips])),
        "max_clip_len": int(max(len(c) for c in clips)),
        "total_detections": int(total_dets),
        "temporally_matched_ratio": float(matched_dets / max(1, total_dets)),
        "mean_track_len": float(np.mean(track_lengths)) if track_lengths else 0.0,
        "tracks_len_ge_2": int(sum(1 for l in track_lengths if l >= 2)),
        "tracks_len_ge_3": int(sum(1 for l in track_lengths if l >= 3)),
    }
    return filtered, stats


@torch.no_grad()
def run_model_inference(model: torch.nn.Module, records: List[Dict], device: torch.device) -> List[Dict]:
    model.eval()
    ds = ThermalSARDataset(records, augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    preds = []
    for batch in loader:
        x = batch["image"].to(device)
        out = model(x)
        preds.extend(decode_detections(out["probs"], out["wh"], out["off"], score_thresh=0.05))
    return preds


def eval_checkpoint(label: str, model: torch.nn.Module, ckpt_path: Path, records: List[Dict], clips, shifts, device):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    model = model.to(device).eval()

    raw_preds = run_model_inference(model, records, device)
    # Match validation operating threshold from metrics.json if present
    m_path = ckpt_path.parent / "metrics.json"
    op_th = 0.5
    if m_path.exists():
        op_th = float(json.load(open(m_path)).get("op_thresh_from_val", 0.5))

    single = evaluate_predictions(raw_preds, records, op_thresh=op_th)
    filt_preds, tr_stats = apply_causal_temporal_filter(raw_preds, clips, shifts)
    multi = evaluate_predictions(filt_preds, records, op_thresh=op_th)

    # Also evaluate empty-frame FPPI at matched best_F1 operating threshold of single-frame
    f1_th = float(single["best_thresh_50"])
    single_at_f1 = evaluate_predictions(raw_preds, records, op_thresh=f1_th)
    multi_at_f1 = evaluate_predictions(filt_preds, records, op_thresh=f1_th)

    res = {
        "checkpoint": str(ckpt_path),
        "op_thresh_val": op_th,
        "best_f1_thresh_single": f1_th,
        "single_frame": {
            "AP50": single["AP50"],
            "AP25": single["AP25"],
            "NWD_AP50": single["NWD_AP50"],
            "F1_50": single["F1_50"],
            "NWD_F1": single["NWD_F1"],
            "FPPI_empty_at_val_th": single["FPPI_empty"],
            "FPPI_empty_at_f1_th": single_at_f1["FPPI_empty"],
            "op_F1_at_f1_th": single_at_f1["op_F1_50"],
            "ECE_50": single["ECE_50"],
        },
        "multi_frame": {
            "AP50": multi["AP50"],
            "AP25": multi["AP25"],
            "NWD_AP50": multi["NWD_AP50"],
            "F1_50": multi["F1_50"],
            "NWD_F1": multi["NWD_F1"],
            "FPPI_empty_at_val_th": multi["FPPI_empty"],
            "FPPI_empty_at_f1_th": multi_at_f1["FPPI_empty"],
            "op_F1_at_f1_th": multi_at_f1["op_F1_50"],
            "ECE_50": multi["ECE_50"],
        },
        "delta": {
            "AP50_pts": (multi["AP50"] - single["AP50"]) * 100.0,
            "NWD_AP50_pts": (multi["NWD_AP50"] - single["NWD_AP50"]) * 100.0,
            "F1_50_pts": (multi["F1_50"] - single["F1_50"]) * 100.0,
            "FPPI_empty_at_f1_rel_pct": (
                (multi_at_f1["FPPI_empty"] - single_at_f1["FPPI_empty"]) / max(1e-9, single_at_f1["FPPI_empty"]) * 100.0
                if single_at_f1["FPPI_empty"] > 0 else 0.0
            ),
        },
        "tracking_stats": tr_stats,
    }
    print(
        f"[{label}] Single -> Multi-Frame: "
        f"AP50 {single['AP50']*100:.2f}% -> {multi['AP50']*100:.2f}% ({res['delta']['AP50_pts']:+.2f}), "
        f"NWD {single['NWD_AP50']*100:.2f}% -> {multi['NWD_AP50']*100:.2f}% ({res['delta']['NWD_AP50_pts']:+.2f}), "
        f"FPPI@F1th {single_at_f1['FPPI_empty']:.3f} -> {multi_at_f1['FPPI_empty']:.3f} "
        f"({res['delta']['FPPI_empty_at_f1_rel_pct']:+.1f}%)"
    )
    return res


def main():
    device = get_device()
    records = load_airesq_records("test")
    # Ensure chronological order by timestamp
    records.sort(key=lambda r: (parse_timestamp_sec(r["filename"]), r["filename"]))
    clips = segment_flight_clips(records, max_gap_sec=10.0)
    print(f"AIResQ test (20240722): {len(records)} frames segmented into {len(clips)} continuous clips "
          f"(mean={np.mean([len(c) for c in clips]):.1f}, max={max(len(c) for c in clips)})")

    shifts = compute_clip_camera_shifts(records, clips)
    mags = [math.hypot(dx, dy) for dx, dy in shifts.values() if dx != 0.0 or dy != 0.0]
    print(f"Phase-correlation camera shift median={np.median(mags):.1f} px, mean={np.mean(mags):.1f} px")

    candidates = [
        ("thermevid_rn18_s42", lambda: ThermEvidNet("resnet18.a1_in1k", pretrained=False),
         EXP / "airesq_thermevid_s42" / "best_fp16.pt"),
        ("thermevid_pvt_v2_b1_s43", lambda: ThermEvidNet("pvt_v2_b1.in1k", pretrained=False),
         EXP / "airesq_thermevid_pvt_v2_b1_s43" / "best_fp16.pt"),
        ("hybrid_detr_pvt_v2_b1_s43", lambda: HybridDETRDet("pvt_v2_b1.in1k", pretrained=False),
         EXP / "airesq_hybrid_detr_pvt_v2_b1_s43" / "best_fp16.pt"),
    ]

    out = {
        "dataset": "airesq_test_20240722",
        "n_frames": len(records),
        "n_clips": len(clips),
        "clip_lengths": [len(c) for c in clips],
        "median_camera_shift_px": float(np.median(mags)) if mags else 0.0,
        "models": {},
    }
    for label, ctor, ckpt in candidates:
        if ckpt.exists():
            out["models"][label] = eval_checkpoint(label, ctor(), ckpt, records, clips, shifts, device)

    out_path = EVID / "multiframe_tracking_airesq.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
