"""
External Official Toolchain Benchmark: Ultralytics YOLO11s & RT-DETR-L (COCO-pretrained, seed 42)
on the exact zero-leakage HIT-UAV and AIResQ splits, evaluated through our unified metrics.py
(AP@50, AP@50:95, AP@75, AP@25, NWD-AP@50, op-F1@50, FPPI_empty, ECE_50, and cross-domain zero-shot).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO, RTDETR

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from datasets import (
    IMG_H, IMG_W,
    load_hituav_records, load_airesq_records, verify_zero_overlap,
)
from metrics import evaluate_predictions, box_iou_matrix, compute_ap_from_matches

YOLO_DATA_ROOT = Path("/tmp/thermevid_yolo_data")
EXP_OUT_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "external_official"
EVIDENCE_OUT = Path(__file__).resolve().parents[1] / "evidence" / "external_official_sota_s42.json"
IOU_THRS = [round(0.50 + 0.05 * i, 2) for i in range(10)]


def compute_coco_map50_95(preds: List[Dict[str, np.ndarray]], records: List[Dict]) -> Dict[str, float]:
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
    return {
        "AP50": aps["AP50"],
        "AP75": aps["AP75"],
        "AP50_95": round(float(np.mean(list(aps.values()))), 4),
    }


def export_split_yolo(dataset_name: str, split_name: str, records: List[Dict]) -> Path:
    img_dir = YOLO_DATA_ROOT / dataset_name / "images" / split_name
    lbl_dir = YOLO_DATA_ROOT / dataset_name / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        stem = Path(rec["filename"]).stem
        dst_img = img_dir / f"{stem}.jpg"
        dst_lbl = lbl_dir / f"{stem}.txt"
        if not dst_img.exists():
            im = Image.open(rec["path"]).convert("L")
            if im.size != (IMG_W, IMG_H):
                im = im.resize((IMG_W, IMG_H), Image.BILINEAR)
            im.convert("RGB").save(dst_img, quality=95)
        lines = []
        for x1, y1, x2, y2 in rec["boxes"]:
            cx = ((x1 + x2) * 0.5) / IMG_W
            cy = ((y1 + y2) * 0.5) / IMG_H
            bw = (x2 - x1) / IMG_W
            bh = (y2 - y1) / IMG_H
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
    return img_dir


def prepare_yolo_datasets() -> Dict[str, Path]:
    ov = verify_zero_overlap()
    print("Zero-overlap verified:", ov, flush=True)
    yamls = {}
    for ds_name, loader in [("hituav", load_hituav_records), ("airesq", load_airesq_records)]:
        for sp in ("train", "val", "test"):
            recs = loader(sp)
            export_split_yolo(ds_name, sp, recs)
        ypath = YOLO_DATA_ROOT / ds_name / f"{ds_name}.yaml"
        ypath.write_text(
            f"path: {YOLO_DATA_ROOT / ds_name}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n"
            f"names:\n  0: person\n"
        )
        yamls[ds_name] = ypath
    return yamls


def load_rgb_512_640(path: str) -> np.ndarray:
    im = Image.open(path).convert("L")
    if im.size != (IMG_W, IMG_H):
        im = im.resize((IMG_W, IMG_H), Image.BILINEAR)
    arr = np.array(im, dtype=np.uint8)
    # Ultralytics expects BGR numpy arrays (H, W, 3); for grayscale BGR == RGB
    return np.stack([arr, arr, arr], axis=-1)


def predict_records(model, records: List[Dict], device: str, imgsz: int = 640, batch_size: int = 16) -> List[Dict[str, np.ndarray]]:
    preds: List[Dict[str, np.ndarray]] = []
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        imgs = [load_rgb_512_640(r["path"]) for r in chunk]
        outs = model.predict(
            imgs,
            imgsz=imgsz,
            conf=0.05,
            iou=0.60,
            max_det=60,
            device=device,
            verbose=False,
        )
        for o in outs:
            if o.boxes is None or len(o.boxes) == 0:
                preds.append({
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                })
            else:
                xyxy = o.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0.0, IMG_W)
                xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0.0, IMG_H)
                sc = o.boxes.conf.detach().cpu().numpy().astype(np.float32)
                preds.append({"boxes": xyxy, "scores": sc})
    return preds


def benchmark_latency(model, device: str, imgsz: int = 640) -> float:
    dummy = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    for _ in range(10):
        model.predict([dummy], imgsz=imgsz, conf=0.05, device=device, verbose=False)
    if device == "mps":
        torch.mps.synchronize()
    times = []
    for _ in range(40):
        t0 = time.perf_counter()
        model.predict([dummy], imgsz=imgsz, conf=0.05, device=device, verbose=False)
        if device == "mps":
            torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2)


def run_one(family: str, dataset: str, yaml_path: Path, epochs: int, batch: int, device: str, seed: int = 42) -> Dict:
    t0 = time.time()
    run_name = f"{dataset}_{family}_s{seed}"
    print(f"\n=== Training {run_name} (epochs={epochs}, batch={batch}, device={device}) ===", flush=True)
    if family == "yolo11s":
        model = YOLO("yolo11s.pt")
        cls = YOLO
    elif family == "rtdetr_l":
        model = RTDETR("rtdetr-l.pt")
        cls = RTDETR
    else:
        raise ValueError(family)

    EXP_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        seed=seed,
        workers=2,
        project=str(EXP_OUT_ROOT),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    train_sec = round(time.time() - t0, 1)

    best_pt = EXP_OUT_ROOT / run_name / "weights" / "best.pt"
    eval_model = cls(str(best_pt))
    n_params = sum(p.numel() for p in eval_model.model.parameters())

    if dataset == "hituav":
        val_recs = load_hituav_records("val")
        test_recs = load_hituav_records("test")
        zs_recs = load_airesq_records("all")
        zs_name = "airesq_all_zeroshot"
    else:
        val_recs = load_airesq_records("val")
        test_recs = load_airesq_records("test")
        zs_recs = load_hituav_records("test")
        zs_name = "hituav_test_zeroshot"

    # Match exact protocol: pick op_thresh on val maximizing val F1@50
    val_preds = predict_records(eval_model, val_recs, device=device)
    val_res = evaluate_predictions(val_preds, val_recs, op_thresh=0.30)
    op_th = float(val_res["best_thresh_50"])

    test_preds = predict_records(eval_model, test_recs, device=device)
    test_res = evaluate_predictions(test_preds, test_recs, op_thresh=op_th)
    test_map = compute_coco_map50_95(test_preds, test_recs)
    test_res["AP50_95"] = test_map["AP50_95"]
    test_res["AP75"] = test_map["AP75"]

    zs_preds = predict_records(eval_model, zs_recs, device=device)
    zs_res = evaluate_predictions(zs_preds, zs_recs, op_thresh=op_th)
    zs_map = compute_coco_map50_95(zs_preds, zs_recs)
    zs_res["AP50_95"] = zs_map["AP50_95"]
    zs_res["AP75"] = zs_map["AP75"]

    lat_ms = benchmark_latency(eval_model, device=device)

    out = {
        "run_id": run_name,
        "family": family,
        "dataset": dataset,
        "seed": seed,
        "epochs": epochs,
        "params": int(n_params),
        "params_M": round(n_params / 1e6, 2),
        "train_time_sec": train_sec,
        "latency_ms_mps": lat_ms,
        "op_thresh_from_val": round(op_th, 4),
        "val_AP50": round(float(val_res["AP50"]), 4),
        "test": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in test_res.items()},
        "zeroshot_target": zs_name,
        "zeroshot": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in zs_res.items()},
        "best_pt": str(best_pt),
    }
    print(
        f"DONE {run_name} ({train_sec}s, {out['params_M']}M, {lat_ms}ms) | "
        f"TEST AP50={test_res['AP50']*100:.2f} AP50:95={test_res['AP50_95']*100:.2f} "
        f"NWD={test_res['NWD_AP50']*100:.2f} opF1={test_res['op_F1_50']*100:.2f} "
        f"FPPI={test_res['FPPI_empty']:.3f} ECE={test_res['ECE_50']:.3f} | "
        f"ZS NWD={zs_res['NWD_AP50']*100:.2f} ZS FPPI={zs_res['FPPI_empty']:.3f}",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke test on AIResQ for both YOLO11s & RT-DETR-L")
    ap.add_argument("--only", choices=["all", "yolo11s", "rtdetr_l"], default="all")
    ap.add_argument("--yolo_epochs", type=int, default=30)
    ap.add_argument("--rtdetr_epochs", type=int, default=12)
    ap.add_argument("--seeds", type=str, default="42", help="Comma-separated seeds, e.g. 42,43,44")
    ap.add_argument("--out", type=str, default=str(EVIDENCE_OUT))
    ap.add_argument("--seed_from", type=str, default="", help="Optional existing JSON to pre-populate results")
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out_path = Path(args.out)
    yamls = prepare_yolo_datasets()
    existing = {}
    if args.seed_from and Path(args.seed_from).exists():
        existing.update(json.loads(Path(args.seed_from).read_text()))
    if out_path.exists():
        existing.update(json.loads(out_path.read_text()))

    if args.smoke:
        for fam, bs in [("yolo11s", 16), ("rtdetr_l", 8)]:
            if args.only != "all" and args.only != fam:
                continue
            run_one(fam, "airesq", yamls["airesq"], epochs=1, batch=bs, device=args.device, seed=42)
        return

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    jobs = []
    if args.only in ("all", "yolo11s"):
        for sd in seeds:
            jobs.extend([
                ("yolo11s", "airesq", args.yolo_epochs, 16, sd),
                ("yolo11s", "hituav", args.yolo_epochs, 16, sd),
            ])
    if args.only in ("all", "rtdetr_l"):
        for sd in seeds:
            jobs.extend([
                ("rtdetr_l", "airesq", args.rtdetr_epochs, 8, sd),
                ("rtdetr_l", "hituav", args.rtdetr_epochs, 8, sd),
            ])

    for fam, ds, ep, bs, sd in jobs:
        run_id = f"{ds}_{fam}_s{sd}"
        if run_id in existing:
            print(f"SKIP {run_id} (already in {out_path})", flush=True)
            continue
        res = run_one(fam, ds, yamls[ds], epochs=ep, batch=bs, device=args.device, seed=sd)
        existing[res["run_id"]] = res
        out_path.write_text(json.dumps(existing, indent=2))
        print(f"Updated {out_path} ({len(existing)} runs)", flush=True)


if __name__ == "__main__":
    main()
