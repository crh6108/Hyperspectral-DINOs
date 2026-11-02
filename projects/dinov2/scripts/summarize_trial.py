"""
Collect every scene's metrics.json under a trial folder into ONE Excel workbook.

  python scripts/summarize_trial.py outputs/ots_inf_mlp_ps14_v1
  # -> outputs/ots_inf_mlp_ps14_v1/ots_inf_mlp_ps14_v1.xlsx

Each metric gets its own sheet, one row per scene, so you can pan through one download:

  Overall        headline numbers per scene + tile counts + pixels removed by cropping
  overall_acc    OA: mean, std, and every fold          average_acc   AA, same layout
  class_accuracy per-class recall (scene x class id)    class_support test tiles per class
  per_fold       one row per scene and fold             confusion     one block per scene
  mse            feature-reconstruction error           mse_aligned   same, affine-aligned
  run_info       model, weights, head, split, seed, patch size

If the XlsxWriter package is missing, the same tables are written to a single stacked CSV
(first column = sheet name) instead, and a message says so.

This file reads the folder name from ``sys.argv`` directly: it takes one value, so the
simple list in ``sys.argv`` is easier to read than a full argument parser.
"""
import csv
import datetime
import json
import math
import sys
from pathlib import Path

NOTE_PIXELS = ("Pixels removed = border rows/columns cropped (split between top/bottom and "
               "left/right, centered) so each scene is a whole number of patch x patch tiles.")
NOTE_TILES = ("A tile is one patch. train_tiles / test_tiles count ALL patches in the scene; "
              "labeled_train / labeled_test count only patches with a class label (the ones "
              "trained on and scored). Under cross-validation the tile counts are the mean per fold.")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def clean(v, digits=4):
    """JSON value -> spreadsheet cell: NaN/None -> blank, floats rounded, lists joined."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, float):
        return round(v, digits)
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    return v


def get(d, *keys):
    """``d[k1][k2]...`` that returns None instead of raising when a key is missing."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def mean_of(rows, key):
    """Mean of ``key`` over the fold records (an int when the folds all agree)."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    m = sum(vals) / len(vals)
    return int(m) if m == int(m) else round(m, 1)


def load_scenes(trial: Path):
    """``([(scene, metrics dict)], [scene names that have no metrics.json])``."""
    scored, unscored = [], []
    for d in sorted(p for p in trial.iterdir() if p.is_dir()):
        f = d / "metrics.json"
        if f.is_file():
            scored.append((d.name, json.loads(f.read_text())))
        elif any(d.glob("*.png")):               # a scene that only got picture panels
            unscored.append(d.name)
    return scored, unscored


# --------------------------------------------------------------------------- #
# Sheets: each is {"rows": [[cell, ...], ...], "bold": {row numbers}}
# --------------------------------------------------------------------------- #
def table(header, body):
    return {"rows": [header] + body, "bold": {0}}


def build_sheets(scored, unscored, trial_name):
    sheets = {}

    # ---- Overall ---------------------------------------------------------------
    head = ["scene", "head", "split (train:test)", "evaluation", "folds scored",
            "OA", "OA std", "AA", "AA std",
            "patches_total", "patches_labeled", "train_tiles", "test_tiles",
            "labeled_train", "labeled_test",
            "original_shape", "kept_shape", "px_removed", "pct_removed",
            "removed_top", "removed_bottom", "removed_left", "removed_right",
            "labeled_px_removed", "label_purity_mean"]
    body = []
    for scene, s in scored:
        sp, t, pf = s.get("split") or {}, s.get("tiling") or {}, s.get("per_fold") or []
        shape = lambda v: None if not v else f"{v[0]} x {v[1]}"        # noqa: E731
        body.append([scene, s.get("classifier"),
                     f"{sp.get('train'):g}:{sp.get('test'):g}" if sp else None,
                     None if not sp else ("cross-validation" if sp.get("cv") else "single split"),
                     f"{s.get('n_folds_scored')}/{s.get('n_folds')}",
                     s.get("overall_accuracy"), s.get("oa_std"),
                     s.get("average_accuracy"), s.get("aa_std"),
                     s.get("patches_total"), s.get("patches_labeled"),
                     mean_of(pf, "train_tiles"), mean_of(pf, "test_tiles"),
                     mean_of(pf, "labeled_train"), mean_of(pf, "labeled_test"),
                     shape(t.get("original_shape")), shape(t.get("kept_shape")),
                     t.get("removed_px"), t.get("removed_pct"),
                     t.get("removed_top"), t.get("removed_bottom"),
                     t.get("removed_left"), t.get("removed_right"),
                     t.get("labeled_removed_px"), s.get("label_purity_mean")])
    for scene in unscored:
        body.append([scene, "(not scored: no labels)"] + [None] * (len(head) - 2))
    sheets["Overall"] = table(head, [[clean(c) for c in r] for r in body])
    notes = [[], ["Notes"], [NOTE_PIXELS], [NOTE_TILES],
             ["OA = overall accuracy (share of test tiles correct); AA = average of the per-class "
              "recalls. Std is across folds (blank for a single split)."]]
    sheets["Overall"]["rows"] += notes
    sheets["Overall"]["bold"].add(len(sheets["Overall"]["rows"]) - len(notes) + 1)

    # ---- overall_acc / average_acc: mean, std, then every fold ------------------
    for name, mean_key, std_key, fold_key in (("overall_acc", "overall_accuracy", "oa_std", "oa"),
                                              ("average_acc", "average_accuracy", "aa_std", "aa")):
        n_folds = max((len(s.get("per_fold") or []) for _, s in scored), default=0)
        head = ["scene", "mean", "std"] + [f"fold {i}" for i in range(1, n_folds + 1)]
        body = []
        for scene, s in scored:
            folds = [r.get(fold_key) for r in (s.get("per_fold") or [])]
            body.append([scene, s.get(mean_key), s.get(std_key)]
                        + folds + [None] * (n_folds - len(folds)))
        sheets[name] = table(head, [[clean(c) for c in r] for r in body])

    # ---- class_accuracy / class_support: scene x class id -------------------------
    ids = sorted({c for _, s in scored for c in s.get("class_ids", [])})
    for name, key in (("class_accuracy", "class_accuracy"), ("class_support", "class_support")):
        body = []
        for scene, s in scored:
            by_class = dict(zip(s.get("class_ids", []), s.get(key, [])))
            body.append([scene] + [by_class.get(c) for c in ids])
        sheets[name] = table(["scene \\ class id"] + ids, [[clean(c) for c in r] for r in body])

    # ---- per_fold: long form -------------------------------------------------------
    head = ["scene", "fold", "train_tiles", "test_tiles", "labeled_train", "labeled_test",
            "OA", "AA", "classes missing from train", "classes missing from test", "skipped because"]
    body = []
    for scene, s in scored:
        for r in s.get("per_fold") or []:
            body.append([scene, r.get("fold"), r.get("train_tiles"), r.get("test_tiles"),
                         r.get("labeled_train"), r.get("labeled_test"), r.get("oa"), r.get("aa"),
                         r.get("missing_in_train") or None, r.get("missing_in_test") or None,
                         r.get("skipped")])
    sheets["per_fold"] = table(head, [[clean(c) for c in r] for r in body])

    # ---- confusion: one block per scene ---------------------------------------------
    rows, bold = [], set()
    for scene, s in scored:
        cids = s.get("class_ids", [])
        bold.add(len(rows))
        rows.append([f"{scene}  (rows = true class, columns = predicted class, test tiles pooled over folds)"])
        bold.add(len(rows))
        rows.append(["true \\ predicted"] + cids)
        for cid, line in zip(cids, s.get("confusion_matrix", [])):
            rows.append([cid] + list(line))
        rows.append([])
    sheets["confusion"] = {"rows": rows, "bold": bold}

    # ---- mse sheets ---------------------------------------------------------------------
    for name, key in (("mse", "mse"), ("mse_aligned", "mse_aligned")):
        sheets[name] = table(["scene", name], [[scene, clean(s.get(key), 6)] for scene, s in scored])

    # ---- run_info -------------------------------------------------------------------------
    head = ["scene", "trial", "model", "weights", "head", "train", "test", "cv (1 = yes)", "seed",
            "patch_size", "generated"]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    body = []
    for scene, s in scored:
        sp = s.get("split") or {}
        body.append([scene, trial_name, s.get("model"), s.get("weights"), s.get("classifier"),
                     sp.get("train"), sp.get("test"), sp.get("cv"), sp.get("seed"),
                     s.get("patch_size"), stamp])
    sheets["run_info"] = table(head, [[clean(c) for c in r] for r in body])
    return sheets


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
def write_xlsx(sheets, path: Path) -> None:
    import xlsxwriter
    wb = xlsxwriter.Workbook(str(path))
    bold = wb.add_format({"bold": True, "bg_color": "#DCE6F2", "text_wrap": True, "valign": "top"})
    wrap = wb.add_format({"text_wrap": False, "italic": True})
    for name, sh in sheets.items():
        ws = wb.add_worksheet(name[:31])                      # Excel limits sheet names to 31 chars
        for r, row in enumerate(sh["rows"]):
            for c, v in enumerate(row):
                if v is None:
                    continue
                fmt = bold if r in sh["bold"] else (wrap if name == "Overall" and len(row) == 1 and r > 0 else None)
                ws.write(r, c, v, fmt)
        width = max((len(str(row[0])) for row in sh["rows"] if row and len(str(row[0])) < 40), default=12)
        ws.set_column(0, 0, min(max(width + 2, 12), 40))
        ws.set_column(1, 40, 14)
        if name not in ("confusion",):
            ws.freeze_panes(1, 1)                              # keep header row + scene column visible
    wb.close()


def write_csv(sheets, path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for name, sh in sheets.items():
            for row in sh["rows"]:
                w.writerow([name] + ["" if v is None else v for v in row])


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/summarize_trial.py <trial folder>")
    trial = Path(sys.argv[1])
    if not trial.is_dir():
        raise SystemExit(f"not a folder: {trial}")
    scored, unscored = load_scenes(trial)
    if not scored:
        raise SystemExit(f"no <scene>/metrics.json under {trial}")

    sheets = build_sheets(scored, unscored, trial.name)
    try:
        out = trial / f"{trial.name}.xlsx"
        write_xlsx(sheets, out)
    except ModuleNotFoundError:
        out = trial / f"{trial.name}.csv"
        write_csv(sheets, out)
        print("XlsxWriter is not installed (pip install XlsxWriter); wrote a stacked CSV instead "
              "(first column = sheet name).")
    print(f"Wrote {out}")
    for row in sheets["Overall"]["rows"][1:len(scored) + len(unscored) + 1]:
        print("  ".join(f"{h}={v}" for h, v in zip(sheets["Overall"]["rows"][0][:9], row[:9])))


if __name__ == "__main__":
    main()
