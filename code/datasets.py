import os
import json
import glob
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


HITUAV_JSON_DIR = os.environ.get("HITUAV_JSON_DIR", str(Path(__file__).resolve().parents[1] / "data/hituav/normal_json/annotations"))
HITUAV_IMG_DIR = os.environ.get("HITUAV_IMG_DIR", str(Path(__file__).resolve().parents[1] / "data/hituav/images"))
AIRESQ_ROOT = os.environ.get("AIRESQ_ROOT", str(Path(__file__).resolve().parents[1] / "data/airesq/Benchmark"))

IMG_H, IMG_W = 512, 640
STRIDE = 4
FEAT_H, FEAT_W = IMG_H // STRIDE, IMG_W // STRIDE  # 128, 160


def parse_hituav_meta(filename: str) -> Dict:
    """Parse HIT-UAV filename: {day0_night1}_{altitude_m}_{angle_deg}_{scene}_{frame}.jpg"""
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_")
    if len(parts) >= 5:
        try:
            return {
                "is_night": int(parts[0]),
                "altitude_m": int(parts[1]),
                "angle_deg": int(parts[2]),
                "scene_id": int(parts[3]),
            }
        except ValueError:
            pass
    return {"is_night": -1, "altitude_m": -1, "angle_deg": -1, "scene_id": -1}


def parse_airesq_date(filename: str) -> str:
    """Extract independent flight date YYYYMMDD from DJI_YYYYMMDDHHMMSS_XXXX_T.JPG."""
    bn = os.path.basename(filename)
    parts = bn.split("_")
    if len(parts) >= 2 and len(parts[1]) >= 8 and parts[1][:8].isdigit():
        return parts[1][:8]
    return "misc"


def parse_airesq_session(filename: str) -> str:
    """Extract flight session YYYYMMDDHH."""
    bn = os.path.basename(filename)
    parts = bn.split("_")
    if len(parts) >= 2 and len(parts[1]) >= 10 and parts[1][:10].isdigit():
        return parts[1][:10]
    return "misc"


def load_hituav_records(split: str) -> List[Dict]:
    assert split in ("train", "val", "test"), f"Invalid HIT-UAV split: {split}"
    ann_path = os.path.join(HITUAV_JSON_DIR, f"{split}.json")
    with open(ann_path, "r") as f:
        data = json.load(f)

    by_img_person: Dict[int, List[List[float]]] = {}
    by_img_conf: Dict[int, List[List[float]]] = {}
    for ann in data["annotation"]:
        img_id = ann["image_id"]
        x, y, w, h = ann["bbox"]
        if w <= 1.0 or h <= 1.0:
            continue
        box = [
            float(max(0.0, x)),
            float(max(0.0, y)),
            float(min(IMG_W, x + w)),
            float(min(IMG_H, y + h)),
        ]
        if box[2] <= box[0] + 1.0 or box[3] <= box[1] + 1.0:
            continue
        cat_id = ann["category_id"]
        if cat_id == 0:  # Person
            by_img_person.setdefault(img_id, []).append(box)
        elif cat_id in (1, 2, 3):  # Car, Bicycle, OtherVehicle (thermal confounders)
            by_img_conf.setdefault(img_id, []).append(box)

    records = []
    for im in data["images"]:
        fn = im["filename"]
        img_path = os.path.join(HITUAV_IMG_DIR, split, fn)
        if not os.path.exists(img_path):
            continue
        meta = parse_hituav_meta(fn)
        meta["date"] = im.get("date_captured", "unknown")
        records.append({
            "image_id": f"hituav_{split}_{im['id']}",
            "filename": fn,
            "path": img_path,
            "dataset": "hituav",
            "split": split,
            "group_unit": meta["date"],
            "boxes": by_img_person.get(im["id"], []),
            "confounder_boxes": by_img_conf.get(im["id"], []),
            "meta": meta,
        })
    return records


AIRESQ_DATE_SPLITS = {
    "train": {"20240612"},
    "val": {"20240528", "20240701", "misc"},
    "test": {"20240722"},
    "all": {"20240612", "20240528", "20240701", "20240722", "misc"},
}


def load_airesq_records(split: str) -> List[Dict]:
    assert split in AIRESQ_DATE_SPLITS, f"Invalid AIResQ split: {split}"
    allowed_dates = AIRESQ_DATE_SPLITS[split]
    img_paths = sorted(glob.glob(os.path.join(AIRESQ_ROOT, "images", "*")))
    records = []
    for p in img_paths:
        fn = os.path.basename(p)
        date = parse_airesq_date(fn)
        if date not in allowed_dates:
            continue
        stem = os.path.splitext(fn)[0]
        lbl_path = os.path.join(AIRESQ_ROOT, "labels", f"{stem}.txt")
        boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    _, cx, cy, bw, bh = map(float, parts[:5])
                    x1 = max(0.0, (cx - bw / 2.0) * IMG_W)
                    y1 = max(0.0, (cy - bh / 2.0) * IMG_H)
                    x2 = min(float(IMG_W), (cx + bw / 2.0) * IMG_W)
                    y2 = min(float(IMG_H), (cy + bh / 2.0) * IMG_H)
                    if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                        boxes.append([x1, y1, x2, y2])
        records.append({
            "image_id": f"airesq_{stem}",
            "filename": fn,
            "path": p,
            "dataset": "airesq",
            "split": split,
            "group_unit": date,
            "session_unit": parse_airesq_session(fn),
            "boxes": boxes,
            "confounder_boxes": [],
            "meta": {"date": date, "session": parse_airesq_session(fn)},
        })
    return records


def verify_zero_overlap() -> Dict:
    """Assert zero image/filename overlap in HIT-UAV and zero flight-date overlap in AIResQ."""
    h_tr = load_hituav_records("train")
    h_va = load_hituav_records("val")
    h_te = load_hituav_records("test")
    s_tr = {r["filename"] for r in h_tr}
    s_va = {r["filename"] for r in h_va}
    s_te = {r["filename"] for r in h_te}
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

    a_tr = load_airesq_records("train")
    a_va = load_airesq_records("val")
    a_te = load_airesq_records("test")
    d_tr = {r["group_unit"] for r in a_tr}
    d_va = {r["group_unit"] for r in a_va}
    d_te = {r["group_unit"] for r in a_te}
    assert len(d_tr & d_va) == 0 and len(d_tr & d_te) == 0 and len(d_va & d_te) == 0

    return {
        "hituav": {"train": len(h_tr), "val": len(h_va), "test": len(h_te), "overlap": 0},
        "airesq": {
            "train": len(a_tr), "val": len(a_va), "test": len(a_te),
            "train_dates": sorted(d_tr), "val_dates": sorted(d_va), "test_dates": sorted(d_te),
            "date_overlap": 0,
        },
    }


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, sigma: float):
    H, W = heatmap.shape
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x0, x1 = max(0, cx - radius), min(W, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(H, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - cx
    ys = np.arange(y0, y1, dtype=np.float32) - cy
    g = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2.0 * sigma * sigma))
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], g)


def build_center_targets(boxes: np.ndarray, max_objs: int = 64) -> Dict[str, np.ndarray]:
    """Build stride-4 Gaussian heatmap, box sizes (in stride-4 pixels), offsets, and binary victim mask."""
    hm = np.zeros((1, FEAT_H, FEAT_W), dtype=np.float32)
    box_mask = np.zeros((1, FEAT_H, FEAT_W), dtype=np.float32)
    ind = np.zeros((max_objs,), dtype=np.int64)
    wh = np.zeros((max_objs, 2), dtype=np.float32)
    off = np.zeros((max_objs, 2), dtype=np.float32)
    reg_mask = np.zeros((max_objs,), dtype=np.float32)
    gt_boxes_f = np.zeros((max_objs, 4), dtype=np.float32)

    n = min(len(boxes), max_objs)
    for i in range(n):
        x1, y1, x2, y2 = boxes[i] / float(STRIDE)
        x1 = np.clip(x1, 0.0, FEAT_W - 1.0)
        x2 = np.clip(x2, 0.0, FEAT_W - 1.0)
        y1 = np.clip(y1, 0.0, FEAT_H - 1.0)
        y2 = np.clip(y2, 0.0, FEAT_H - 1.0)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0.25 or bh <= 0.25:
            continue
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        ix, iy = int(cx), int(cy)
        ix = min(max(ix, 0), FEAT_W - 1)
        iy = min(max(iy, 0), FEAT_H - 1)

        # Adaptive sigma: minimum 1.5 grid cells so tiny 6-10 px victims have clean peak supervision
        sigma = max(1.5, min(6.0, 0.22 * max(bw, bh)))
        draw_gaussian(hm[0], ix, iy, sigma)

        # Dilated box mask for excluding victim vicinity when mining hard thermal clutter
        pad = 2
        bx1, by1 = max(0, int(math.floor(x1)) - pad), max(0, int(math.floor(y1)) - pad)
        bx2, by2 = min(FEAT_W, int(math.ceil(x2)) + pad + 1), min(FEAT_H, int(math.ceil(y2)) + pad + 1)
        box_mask[0, by1:by2, bx1:bx2] = 1.0

        ind[i] = iy * FEAT_W + ix
        wh[i] = [bw, bh]
        off[i] = [cx - ix, cy - iy]
        reg_mask[i] = 1.0
        gt_boxes_f[i] = [x1, y1, x2, y2]

    return {
        "hm": hm,
        "box_mask": box_mask,
        "ind": ind,
        "wh": wh,
        "off": off,
        "reg_mask": reg_mask,
        "gt_boxes_f": gt_boxes_f,
    }


class ThermalSARDataset(Dataset):
    def __init__(self, records: List[Dict], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def _load_gray(self, path: str) -> np.ndarray:
        im = Image.open(path)
        arr = np.array(im, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.shape != (IMG_H, IMG_W):
            im_r = Image.fromarray(arr.astype(np.uint8)).resize((IMG_W, IMG_H), Image.BILINEAR)
            arr = np.array(im_r, dtype=np.float32)
        return arr / 255.0

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        img = self._load_gray(rec["path"])  # (512, 640) in [0, 1]
        boxes = np.array(rec["boxes"], dtype=np.float32).reshape(-1, 4).copy()

        if self.augment:
            # 1. Horizontal flip
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                if len(boxes) > 0:
                    x1 = IMG_W - boxes[:, 2]
                    x2 = IMG_W - boxes[:, 0]
                    boxes[:, 0] = x1
                    boxes[:, 2] = x2

            # 2. Random multi-scale & translation jitter (bridges UAV altitude shifts across all models)
            if random.random() < 0.65:
                scale = random.uniform(0.65, 1.25)
                new_h, new_w = int(round(IMG_H * scale)), int(round(IMG_W * scale))
                im_s = Image.fromarray((np.clip(img, 0, 1) * 255.0).astype(np.uint8)).resize(
                    (new_w, new_h), Image.BILINEAR
                )
                arr_s = np.array(im_s, dtype=np.float32) / 255.0
                canvas = np.full((IMG_H, IMG_W), float(arr_s.mean()), dtype=np.float32)
                if scale >= 1.0:
                    ox = random.randint(0, max(0, new_w - IMG_W))
                    oy = random.randint(0, max(0, new_h - IMG_H))
                    canvas = arr_s[oy:oy + IMG_H, ox:ox + IMG_W]
                    dx, dy = -ox, -oy
                else:
                    ox = random.randint(0, max(0, IMG_W - new_w))
                    oy = random.randint(0, max(0, IMG_H - new_h))
                    canvas[oy:oy + new_h, ox:ox + new_w] = arr_s
                    dx, dy = ox, oy
                img = canvas
                if len(boxes) > 0:
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * scale + dx, 0.0, IMG_W)
                    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * scale + dy, 0.0, IMG_H)
                    keep = (boxes[:, 2] - boxes[:, 0] >= 3.0) & (boxes[:, 3] - boxes[:, 1] >= 3.0)
                    boxes = boxes[keep]

            # 3. Thermal gain/offset jitter (fairly applied to ALL models & baselines)
            if random.random() < 0.7:
                gain = random.uniform(0.80, 1.20)
                offset = random.uniform(-0.12, 0.12)
                img = np.clip(img * gain + offset, 0.0, 1.0)

            # 4. Mild thermal sensor noise
            if random.random() < 0.3:
                noise = np.random.normal(0.0, 0.015, size=img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)

        targets = build_center_targets(boxes)
        return {
            "image": torch.from_numpy(img[None, :, :]),  # (1, 512, 640)
            "hm": torch.from_numpy(targets["hm"]),
            "box_mask": torch.from_numpy(targets["box_mask"]),
            "ind": torch.from_numpy(targets["ind"]),
            "wh": torch.from_numpy(targets["wh"]),
            "off": torch.from_numpy(targets["off"]),
            "reg_mask": torch.from_numpy(targets["reg_mask"]),
            "gt_boxes_f": torch.from_numpy(targets["gt_boxes_f"]),
            "idx": idx,
        }
