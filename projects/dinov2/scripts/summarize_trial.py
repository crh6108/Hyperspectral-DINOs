"""
Collect each scene's metrics.json under a trial dir into one summary.csv.

  python scripts/summarize_trial.py outputs/inf_patchsize14_kmeans2_trial1
"""
import csv
import json
import sys
from pathlib import Path

trial = Path(sys.argv[1])
rows = []
for f in sorted(trial.glob("*/metrics.json")):
    s = json.loads(f.read_text())
    rows.append({
        "scene": f.parent.name,
        "n_classes": len(s["class_ids"]),
        "n_tiles": s["n_tiles"],
        "n_labeled_pixels": s["n_labeled_pixels"],
        "overall_accuracy": round(s["overall_accuracy"], 4),
        "average_accuracy": round(s["average_accuracy"], 4),
        "mse": round(s["mse"], 5),
        "mse_aligned": round(s["mse_aligned"], 5),
    })
if not rows:
    raise SystemExit(f"no metrics.json under {trial}")
with open(trial / "summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print("  ".join(f"{k}={v}" for k, v in r.items()))
