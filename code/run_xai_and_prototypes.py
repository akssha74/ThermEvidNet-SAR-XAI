"""Run full quantitative XAI benchmark + prototype patch retrieval + qualitative visualization dumps."""
import os

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from datasets import load_hituav_records, load_airesq_records, ThermalSARDataset, IMG_H, IMG_W, STRIDE, FEAT_H, FEAT_W
from models import ThermEvidNet, CenterDetBB, MonoProtoDet, mine_hard_thermal_clutter
from xai_eval import evaluate_xai_suite, compute_intrinsic_thermevid_map, compute_posthoc_cam


def load_fp16_model(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    return model.to(device).eval()


@torch.no_grad()
def retrieve_prototype_patches(
    model: ThermEvidNet,
    records: List[Dict],
    device: torch.device,
    patch_radius: int = 24,
    max_scan: int = 400,
) -> Dict:
    """Retrieve the top-activating real thermal training patches for each learned human & clutter prototype."""
    ds = ThermalSARDataset(records[:max_scan], augment=False)
    n_pos = model.n_pos_protos
    n_clut = model.n_clutter_protos
    best_pos = [(-1e9, None) for _ in range(n_pos)]
    best_clut = [(-1e9, None) for _ in range(n_clut)]

    for i in range(len(ds)):
        item = ds[i]
        rec = records[i]
        x = item["image"].unsqueeze(0).to(device)
        out = model(x)
        img_np = item["image"][0].numpy()

        # Human prototypes at GT victim centers
        pos_sims = out["pos_sims"][0].cpu().numpy()  # (K_p, H', W')
        for bx1, by1, bx2, by2 in rec["boxes"]:
            cx_px = int(round(0.5 * (bx1 + bx2)))
            cy_px = int(round(0.5 * (by1 + by2)))
            gx = int(np.clip(cx_px // STRIDE, 0, FEAT_W - 1))
            gy = int(np.clip(cy_px // STRIDE, 0, FEAT_H - 1))
            for k in range(n_pos):
                sc = float(pos_sims[k, gy, gx])
                if sc > best_pos[k][0]:
                    patch = _crop_patch(img_np, cx_px, cy_px, patch_radius)
                    best_pos[k] = (sc, {
                        "score": sc, "filename": rec["filename"], "cx": cx_px, "cy": cy_px,
                        "box": [float(bx1), float(by1), float(bx2), float(by2)],
                        "patch": patch.tolist(),
                    })

        # Clutter prototypes at self-mined bright non-victim hotspots
        clut_sims = out["clut_sims"][0].cpu().numpy()  # (K_c, H', W')
        bm = item["box_mask"].unsqueeze(0).to(device)
        c_idx = mine_hard_thermal_clutter(out["scr_s4"], bm, top_m=8)[0].cpu().numpy()
        for flat_i in c_idx:
            gy, gx = int(flat_i // FEAT_W), int(flat_i % FEAT_W)
            cx_px, cy_px = gx * STRIDE + 2, gy * STRIDE + 2
            for k in range(n_clut):
                sc = float(clut_sims[k, gy, gx])
                if sc > best_clut[k][0]:
                    patch = _crop_patch(img_np, cx_px, cy_px, patch_radius)
                    best_clut[k] = (sc, {
                        "score": sc, "filename": rec["filename"], "cx": cx_px, "cy": cy_px,
                        "patch": patch.tolist(),
                    })

    return {
        "pos_prototypes": [v[1] for v in best_pos],
        "clutter_prototypes": [v[1] for v in best_clut],
    }


def _crop_patch(img: np.ndarray, cx: int, cy: int, r: int) -> np.ndarray:
    H, W = img.shape
    pad = np.pad(img, ((r, r), (r, r)), mode="reflect")
    return pad[cy:cy + 2 * r, cx:cx + 2 * r]


def dump_qualitative_examples(
    te_model: ThermEvidNet,
    bb_model: CenterDetBB,
    records: List[Dict],
    device: torch.device,
    out_npz: str,
    n_examples: int = 4,
    reuse_npz: str = None,
):
    """Select diverse high-value SAR test scenes (clear victims + bright hot clutter) and save all maps."""
    ds = ThermalSARDataset(records, augment=False)
    candidates = []
    for i, rec in enumerate(records):
        if len(rec["boxes"]) >= 1:
            # Prefer frames with both victims and confounders/bright clutter
            score = len(rec["boxes"]) + 2 * len(rec.get("confounder_boxes", []))
            candidates.append((score, i))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    # Pick evenly across top candidates for diversity
    chosen = [candidates[k][1] for k in range(0, min(len(candidates), n_examples * 8), 8)][:n_examples]

    prev_arrs = np.load(reuse_npz) if (reuse_npz and os.path.exists(reuse_npz)) else None
    saved = {}
    meta_list = []
    for j, idx in enumerate(chosen):
        item = ds[idx]
        rec = records[idx]
        x = item["image"].unsqueeze(0).to(device)
        sal_te, maps_te, _ = compute_intrinsic_thermevid_map(te_model, x)
        if bb_model is not None:
            sal_gc, _ = compute_posthoc_cam(bb_model, x, method="gradcam")
            sal_lc, _ = compute_posthoc_cam(bb_model, x, method="layercam")
        elif prev_arrs is not None:
            sal_gc = prev_arrs[f"sal_gc_{j}"]
            sal_lc = prev_arrs[f"sal_lc_{j}"]
        else:
            sal_gc = np.zeros_like(sal_te)
            sal_lc = np.zeros_like(sal_te)

        with torch.no_grad():
            out = te_model(x)
            w = te_model.get_evidence_weights().cpu().numpy()
            b = float(te_model.bias.cpu().item())

            # Victim center attribution card (first GT box)
            bx1, by1, bx2, by2 = rec["boxes"][0]
            vgx = int(np.clip(0.5 * (bx1 + bx2) / STRIDE, 0, FEAT_W - 1))
            vgy = int(np.clip(0.5 * (by1 + by2) / STRIDE, 0, FEAT_H - 1))
            victim_card = {
                "xy_px": [float(0.5 * (bx1 + bx2)), float(0.5 * (by1 + by2))],
                "phi_hot": float(out["phi_hot"][0, 0, vgy, vgx].item()),
                "phi_shape": float(out["phi_shape"][0, 0, vgy, vgx].item()),
                "phi_ctx": float(out["phi_ctx"][0, 0, vgy, vgx].item()),
                "phi_veto": float(out["phi_veto"][0, 0, vgy, vgx].item()),
                "bias": b,
                "logit": float(out["logits"][0, 0, vgy, vgx].item()),
                "prob": float(out["probs"][0, 0, vgy, vgx].item()),
            }

            # Brightest rejected thermal clutter hotspot attribution card
            bm = item["box_mask"].unsqueeze(0).to(device)
            c_idx = mine_hard_thermal_clutter(out["scr_s4"], bm, top_m=1)[0, 0].item()
            cgy, cgx = int(c_idx // FEAT_W), int(c_idx % FEAT_W)
            clutter_card = {
                "xy_px": [float(cgx * STRIDE + 2), float(cgy * STRIDE + 2)],
                "phi_hot": float(out["phi_hot"][0, 0, cgy, cgx].item()),
                "phi_shape": float(out["phi_shape"][0, 0, cgy, cgx].item()),
                "phi_ctx": float(out["phi_ctx"][0, 0, cgy, cgx].item()),
                "phi_veto": float(out["phi_veto"][0, 0, cgy, cgx].item()),
                "bias": b,
                "logit": float(out["logits"][0, 0, cgy, cgx].item()),
                "prob": float(out["probs"][0, 0, cgy, cgx].item()),
            }

        saved[f"img_{j}"] = item["image"][0].numpy()
        saved[f"sal_te_{j}"] = sal_te
        saved[f"sal_gc_{j}"] = sal_gc
        saved[f"sal_lc_{j}"] = sal_lc
        for k, v in maps_te.items():
            saved[f"{k}_{j}"] = v
        meta_list.append({
            "filename": rec["filename"],
            "boxes": rec["boxes"],
            "confounder_boxes": rec.get("confounder_boxes", []),
            "victim_card": victim_card,
            "clutter_card": clutter_card,
            "weights": w.tolist(),
        })

    np.savez_compressed(out_npz, **saved)
    with open(out_npz.replace(".npz", ".json"), "w") as f:
        json.dump(meta_list, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hituav", "airesq"])
    ap.add_argument("--te_ckpt", required=True)
    ap.add_argument("--bb_ckpt", default=None)
    ap.add_argument("--mp_ckpt", default=None)
    ap.add_argument("--reuse_baselines_json", default=None)
    ap.add_argument("--reuse_qual_npz", default=None)
    ap.add_argument("--backbone", default="resnet18.a1_in1k")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_images", type=int, default=120)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    te_model = load_fp16_model(ThermEvidNet(backbone_name=args.backbone, pretrained=False), args.te_ckpt, device)
    bb_model = load_fp16_model(CenterDetBB(backbone_name=args.backbone, pretrained=False), args.bb_ckpt, device) if args.bb_ckpt else None
    mp_model = load_fp16_model(MonoProtoDet(backbone_name=args.backbone, pretrained=False), args.mp_ckpt, device) if args.mp_ckpt else None
    reuse_base = json.load(open(args.reuse_baselines_json)) if args.reuse_baselines_json else None

    if args.dataset == "hituav":
        tr_recs = load_hituav_records("train")
        te_recs = load_hituav_records("test")
    else:
        tr_recs = load_airesq_records("train")
        te_recs = load_airesq_records("test")

    print(f"Running quantitative XAI suite on {args.dataset} test ({args.max_images} positive frames)...", flush=True)
    xai_res = evaluate_xai_suite(te_model, bb_model, mp_model, te_recs, device, max_images=args.max_images, reuse_baselines=reuse_base)
    with open(out_dir / f"xai_{args.dataset}.json", "w") as f:
        json.dump(xai_res, f, indent=2)
    print(f"Saved xai_{args.dataset}.json! Summary:", flush=True)
    for m, d in xai_res["methods"].items():
        print(f"  {m:22s}: EBPG={d['ebpg']:.4f} PG={d['pg_hit']:.3f} IoU={d['iou']:.4f} Ins={d['ins_auc']:.4f} Del={d['del_auc']:.4f} ms={d['ms']:.1f}", flush=True)
    print("  Veto AUROC (clutter vs victim):", xai_res["veto_selectivity"]["clutter_vs_victim_auroc"],
          "vehicle AUROC:", xai_res["veto_selectivity"]["vehicle_vs_victim_auroc"], flush=True)

    print(f"Retrieving learned prototype patches on {args.dataset} train...", flush=True)
    protos = retrieve_prototype_patches(te_model, tr_recs, device)
    with open(out_dir / f"prototypes_{args.dataset}.json", "w") as f:
        json.dump(protos, f)

    print(f"Dumping qualitative examples for {args.dataset}...", flush=True)
    dump_qualitative_examples(te_model, bb_model, te_recs, device, str(out_dir / f"qual_{args.dataset}.npz"), reuse_npz=args.reuse_qual_npz)
    print("ALL XAI ARTIFACTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
