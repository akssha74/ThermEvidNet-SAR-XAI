"""Aggregate all experiment metrics into a single verified evidence registry JSON."""
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
EVID = ROOT / "evidence"


def agg_seeds(run_dirs: List[Path], split_key: str, metrics: List[str]) -> Dict:
    vals = {m: [] for m in metrics}
    params = []
    fps = []
    lat = []
    for d in run_dirs:
        p = d / "metrics.json"
        if not p.exists():
            continue
        j = json.load(open(p))
        if split_key not in j:
            continue
        for m in metrics:
            vals[m].append(float(j[split_key][m]))
        params.append(int(j["n_params"]))
        fps.append(float(j["fps_mps"]))
        lat.append(float(j["latency_ms_mps"]))
    out = {"n_seeds": len(vals[metrics[0]]) if metrics else 0}
    if params:
        out["n_params"] = params[0]
        out["fps_mean"] = float(np.mean(fps))
        out["latency_ms_mean"] = float(np.mean(lat))
    for m, arr in vals.items():
        if arr:
            out[f"{m}_mean"] = float(np.mean(arr))
            out[f"{m}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            out[f"{m}_runs"] = arr
    return out


def main():
    det_metrics = ["AP50", "AP25", "NWD_AP50", "F1_50", "P_50", "R_50", "FPPI_empty", "ECE_50", "ECE_NWD", "op_F1_50", "op_P_50", "op_R_50"]
    summary = {"hituav": {}, "airesq": {}, "hituav_subgroups": {}, "xai": {}}

    # HIT-UAV multi-seed headline models
    for m in ("thermevid", "centerdet_bb", "blackbox_attn", "monoproto"):
        dirs = [EXP / f"hituav_{m}_s{s}" for s in (42, 43, 44)]
        summary["hituav"][m] = {
            "test": agg_seeds(dirs, "test", det_metrics),
            "airesq_all_zeroshot": agg_seeds(dirs, "airesq_all_zeroshot", det_metrics),
        }

    # HIT-UAV ablations, ViT & 2024-2026 SOTA modern backbones (seed 42)
    for tag in ("thermevid_no_cstc", "thermevid_no_veto", "thermevid_no_proto", "thermevid_no_nwd", "thermevid_no_orth",
                "centerdet_bb_giou",
                "thermevid_pvt_v2_b0", "centerdet_bb_pvt_v2_b0",
                "thermevid_pvt_v2_b1", "thermevid_convnext_tiny", "panet_det_convnext_tiny", "hybrid_detr_pvt_v2_b1"):
        d = EXP / f"hituav_{tag}_s42"
        if (d / "metrics.json").exists():
            j = json.load(open(d / "metrics.json"))
            summary["hituav"][tag] = {
                "n_params": j["n_params"],
                "latency_ms": j["latency_ms_mps"],
                "fps": j["fps_mps"],
                "test": {k: j["test"][k] for k in det_metrics},
                "airesq_all_zeroshot": {k: j["airesq_all_zeroshot"][k] for k in det_metrics},
            }

    # HIT-UAV subgroups (3-seed mean for thermevid vs centerdet_bb)
    for m in ("thermevid", "centerdet_bb", "blackbox_attn", "monoproto"):
        sub_agg = {}
        for s in (42, 43, 44):
            p = EXP / f"hituav_{m}_s{s}" / "metrics.json"
            if not p.exists():
                continue
            j = json.load(open(p))
            for sg, sg_met in j.get("subgroups", {}).items():
                sub_agg.setdefault(sg, []).append(sg_met)
        summary["hituav_subgroups"][m] = {}
        for sg, lst in sub_agg.items():
            summary["hituav_subgroups"][m][sg] = {
                "n_images": lst[0]["n_images"],
                "n_gt": lst[0]["n_gt"],
                "AP50_mean": float(np.mean([x["AP50"] for x in lst])),
                "AP50_std": float(np.std([x["AP50"] for x in lst], ddof=1)) if len(lst) > 1 else 0.0,
                "NWD_AP50_mean": float(np.mean([x["NWD_AP50"] for x in lst])),
            }

    # AIResQ multi-seed headline models
    for m in ("thermevid", "centerdet_bb", "blackbox_attn", "monoproto"):
        dirs = [EXP / f"airesq_{m}_s{s}" for s in (42, 43, 44)]
        summary["airesq"][m] = {
            "test": agg_seeds(dirs, "test", det_metrics),
            "hituav_test_zeroshot": agg_seeds(dirs, "hituav_test_zeroshot", det_metrics),
        }

    # AIResQ ablations, ViT & 2024-2026 SOTA modern backbones
    for tag in ("thermevid_no_cstc", "thermevid_no_veto", "thermevid_no_nwd",
                "centerdet_bb_giou",
                "thermevid_pvt_v2_b0", "centerdet_bb_pvt_v2_b0",
                "thermevid_pvt_v2_b1", "thermevid_convnext_tiny", "panet_det_convnext_tiny", "hybrid_detr_pvt_v2_b1"):
        d = EXP / f"airesq_{tag}_s42"
        if (d / "metrics.json").exists():
            j = json.load(open(d / "metrics.json"))
            summary["airesq"][tag] = {
                "n_params": j["n_params"],
                "latency_ms": j["latency_ms_mps"],
                "fps": j["fps_mps"],
                "test": {k: j["test"][k] for k in det_metrics},
                "hituav_test_zeroshot": {k: j["hituav_test_zeroshot"][k] for k in det_metrics},
            }

    # XAI summaries
    for ds in ("hituav", "airesq"):
        xp = EVID / f"xai_{ds}.json"
        if xp.exists():
            summary["xai"][ds] = json.load(open(xp))

    for name, fn in (
        ("xai_fair_hituav", "xai_fair_hituav.json"),
        ("xai_fair_airesq", "xai_fair_airesq.json"),
        ("latency", "latency.json"),
        ("causal_intervention", "causal_intervention.json"),
        ("balanced_proto_diagnostic", "balanced_proto_diagnostic.json"),
        ("multiframe_tracking_airesq", "multiframe_tracking_airesq.json"),
    ):
        fp = EVID / fn
        if fp.exists():
            d = json.load(open(fp))
            d.pop("per_image", None)
            summary[name] = d

    # Multi-seed aggregations for Part A (5 HIT-UAV ablations) and Part B (PVT-v2-B1 SOTA pair)
    summary["hituav_multiseed_extra"] = {}
    for tag in ("thermevid_no_cstc", "thermevid_no_veto", "thermevid_no_proto", "thermevid_no_nwd", "thermevid_no_orth",
                "thermevid_pvt_v2_b1", "hybrid_detr_pvt_v2_b1"):
        dirs = [EXP / f"hituav_{tag}_s{s}" for s in (42, 43, 44) if (EXP / f"hituav_{tag}_s{s}" / "metrics.json").exists()]
        if dirs:
            summary["hituav_multiseed_extra"][tag] = {
                "test": agg_seeds(dirs, "test", det_metrics),
                "airesq_all_zeroshot": agg_seeds(dirs, "airesq_all_zeroshot", det_metrics),
            }

    summary["airesq_multiseed_extra"] = {}
    for tag in ("thermevid_pvt_v2_b1", "hybrid_detr_pvt_v2_b1"):
        dirs = [EXP / f"airesq_{tag}_s{s}" for s in (42, 43, 44) if (EXP / f"airesq_{tag}_s{s}" / "metrics.json").exists()]
        if dirs:
            summary["airesq_multiseed_extra"][tag] = {
                "test": agg_seeds(dirs, "test", det_metrics),
                "hituav_test_zeroshot": agg_seeds(dirs, "hituav_test_zeroshot", det_metrics),
            }

    if (EXP / "hituav_thermevid_balanced_proto_s42" / "metrics.json").exists():
        j = json.load(open(EXP / "hituav_thermevid_balanced_proto_s42" / "metrics.json"))
        summary["hituav"]["thermevid_balanced_proto"] = {
            "n_params": j["n_params"],
            "latency_ms": j["latency_ms_mps"],
            "fps": j["fps_mps"],
            "test": {k: j["test"][k] for k in det_metrics},
            "airesq_all_zeroshot": {k: j["airesq_all_zeroshot"][k] for k in det_metrics},
        }

    out_p = EVID / "all_results_summary.json"
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_p} cleanly!")

    from record_runs import export_ledger
    export_ledger(EXP, EVID)


if __name__ == "__main__":
    main()
