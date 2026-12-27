"""Export every completed experiment run/seed individually to CSV and JSON ledgers.

Scans `experiments/*/metrics.json` so every single (dataset, model, backbone, seed)
run is recorded separately with its validation, frozen test, subgroup, zero-shot,
efficiency, and learned evidence weight metrics.
"""
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
EVID = ROOT / "evidence"


CSV_FIELDS = [
    "run_id",
    "dataset",
    "model_type",
    "backbone",
    "seed",
    "epochs",
    "best_epoch",
    "n_params",
    "train_seconds",
    "latency_ms_mps",
    "fps_mps",
    "val_AP50",
    "val_NWD_AP50",
    "test_AP50",
    "test_AP25",
    "test_NWD_AP50",
    "test_F1_50",
    "test_op_F1_50",
    "test_FPPI_empty",
    "test_ECE_50",
    "zeroshot_target",
    "zeroshot_AP50",
    "zeroshot_AP25",
    "zeroshot_NWD_AP50",
    "zeroshot_FPPI_empty",
    "day_AP50",
    "night_AP50",
    "alt_60_80m_AP50",
    "alt_90_100m_AP50",
    "alt_110_130m_AP50",
    "learned_weights",
    "learned_bias",
    "metrics_path",
]


def _r(val: Any, nd: int = 4) -> Any:
    if val is None:
        return ""
    return round(float(val), nd)


def collect_runs(exp_dir: Path = EXP) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for mp in sorted(exp_dir.glob("*/metrics.json")):
        j = json.loads(mp.read_text())
        run_id = mp.parent.name
        ds = j.get("dataset", "")
        zs_key = "airesq_all_zeroshot" if "airesq_all_zeroshot" in j else (
            "hituav_test_zeroshot" if "hituav_test_zeroshot" in j else ""
        )
        val = j.get("val", {})
        tst = j.get("test", {})
        zs = j.get(zs_key, {}) if zs_key else {}
        sg = j.get("subgroups", {})
        lw = j.get("learned_weights")
        row = {
            "run_id": run_id,
            "dataset": ds,
            "model_type": j.get("model_type", ""),
            "backbone": j.get("backbone", ""),
            "seed": j.get("seed", ""),
            "epochs": j.get("epochs", ""),
            "best_epoch": j.get("best_epoch", ""),
            "n_params": j.get("n_params", ""),
            "train_seconds": _r(j.get("train_seconds"), 1),
            "latency_ms_mps": _r(j.get("latency_ms_mps"), 2),
            "fps_mps": _r(j.get("fps_mps"), 1),
            "val_AP50": _r(val.get("AP50")),
            "val_NWD_AP50": _r(val.get("NWD_AP50")),
            "test_AP50": _r(tst.get("AP50")),
            "test_AP25": _r(tst.get("AP25")),
            "test_NWD_AP50": _r(tst.get("NWD_AP50")),
            "test_F1_50": _r(tst.get("F1_50")),
            "test_op_F1_50": _r(tst.get("op_F1_50")),
            "test_FPPI_empty": _r(tst.get("FPPI_empty")),
            "test_ECE_50": _r(tst.get("ECE_50")),
            "zeroshot_target": zs_key,
            "zeroshot_AP50": _r(zs.get("AP50")),
            "zeroshot_AP25": _r(zs.get("AP25")),
            "zeroshot_NWD_AP50": _r(zs.get("NWD_AP50")),
            "zeroshot_FPPI_empty": _r(zs.get("FPPI_empty")),
            "day_AP50": _r(sg.get("day", {}).get("AP50")),
            "night_AP50": _r(sg.get("night", {}).get("AP50")),
            "alt_60_80m_AP50": _r(sg.get("alt_60_80m", {}).get("AP50")),
            "alt_90_100m_AP50": _r(sg.get("alt_90_100m", {}).get("AP50")),
            "alt_110_130m_AP50": _r(sg.get("alt_110_130m", {}).get("AP50")),
            "learned_weights": json.dumps([round(float(x), 3) for x in lw]) if lw is not None else "",
            "learned_bias": _r(j.get("learned_bias"), 3) if j.get("learned_bias") is not None else "",
            "metrics_path": str(mp.relative_to(ROOT)),
        }
        rows.append(row)
    rows.sort(key=lambda r: (r["dataset"], -(float(r["test_AP50"]) if r["test_AP50"] != "" else -1.0), r["run_id"]))
    return rows


def export_ledger(exp_dir: Path = EXP, evid_dir: Path = EVID) -> Dict[str, Any]:
    evid_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_runs(exp_dir)

    csv_path = evid_dir / "per_run_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    best_by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in sorted({r["dataset"] for r in rows}):
        ds_rows = [r for r in rows if r["dataset"] == ds]
        best_test = max(ds_rows, key=lambda r: float(r["test_AP50"]))
        best_zs = max(ds_rows, key=lambda r: float(r["zeroshot_NWD_AP50"]) if r["zeroshot_NWD_AP50"] != "" else -1.0)
        best_by_dataset[ds] = {
            "best_test_AP50_run": best_test["run_id"],
            "best_test_AP50": best_test["test_AP50"],
            "best_zeroshot_NWD_run": best_zs["run_id"],
            "best_zeroshot_NWD_AP50": best_zs["zeroshot_NWD_AP50"],
        }

    payload = {
        "n_completed_runs": len(rows),
        "best_by_dataset": best_by_dataset,
        "runs": rows,
    }
    json_path = evid_dir / "per_run_results.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"Exported {len(rows)} individual run records -> {csv_path} & {json_path}")
    return payload


if __name__ == "__main__":
    export_ledger()
