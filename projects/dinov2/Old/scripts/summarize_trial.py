"""
Collect every scene's metrics.json under a trial folder into ONE Excel workbook.

  python scripts/summarize_trial.py outputs/ots_inf_mlp_ps14_v1
  # -> outputs/ots_inf_mlp_ps14_v1/ots_inf_mlp_ps14_v1.xlsx

One sheet per benchmark, plus an overview sheet and a run-info sheet:

  Overall      one row per benchmark: OA, AA, precision, recall, F1 (each as "mean ± std"),
               feature-reconstruction MSE, tile counts, pixels removed by cropping
  <Scene>      one sheet PER benchmark (IndianPines, Houston13, Salinas, ...): its headline
               numbers, per-class recall / precision / F1 (each "mean ± std" over the folds),
               the confusion matrix, and one row per fold
  run_info     model, weights, head, split, seed, patch size

A standard deviation sits in the SAME cell as its mean ("0.8123 ± 0.0123"), so those cells
are text, not numbers. The std is across cross-validation folds; a single split has no
spread, so its cells show the bare mean.

If the XlsxWriter package is missing, the same tables are written to a single stacked CSV
(first column = sheet name) instead, and a message says so.

This file reads the folder name from ``sys.argv`` directly: it takes one value, so the
simple list in ``sys.argv`` is easier to read than a full argument parser.
"""
import csv
import datetime
import json
import math
import re
import sys
from pathlib import Path

PM = "±"                                    # plus-or-minus sign used between a mean and its std

NOTE_PIXELS = ("Pixels removed = border rows/columns cropped (split between top/bottom and "
               "left/right, centered) so each scene is a whole number of patch x patch tiles.")
NOTE_TILES = ("A tile is one patch. train_tiles / test_tiles count ALL patches in the scene; "
              "labeled_train / labeled_test count only patches with a class label (the ones "
              "trained on and scored). Under cross-validation the tile counts are the mean per fold.")
NOTE_METRICS = ("OA = overall accuracy (share of test tiles correct). Recall = of the tiles that ARE "
                "a class, the share found; Precision = of the tiles the head CALLED a class, the "
                "share that really are; F1 = harmonic mean of the two. Precision / Recall / F1 here "
                "are MACRO averages (every class counts equally, so rare classes matter as much as "
                "common ones): macro recall is the same number as AA. Micro-averaged precision / "
                "recall / F1 all equal OA for single-label tiles.")
NOTE_STD = (f"'a {PM} b' = mean {PM} standard deviation across the cross-validation folds (population "
            "std). A single split, or a class scored in only one fold, has no spread and shows the "
            "bare mean.")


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


def pm(mean, std=None, digits=4):
    """``'0.8123 ± 0.0123'`` (``'0.8123'`` with no std, ``None`` -> blank cell)."""
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return None
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} {PM} {std:.{digits}f}"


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


def shape_text(v):
    return None if not v else f"{v[0]} x {v[1]}"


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


def prf_from_confusion(cm):
    """Per-class (precision, recall, f1) lists from a confusion matrix (rows = true class).

    Pure python twin of ``eodino.metrics._prf``, used only for metrics.json files written
    before precision / recall / F1 were stored in them. None = class has no true tiles.
    """
    n = len(cm)
    prec, rec, f1 = [], [], []
    for i in range(n):
        support = sum(cm[i])
        called = sum(cm[j][i] for j in range(n))
        if support == 0:
            prec.append(None), rec.append(None), f1.append(None)
            continue
        r = cm[i][i] / support
        p = cm[i][i] / called if called else 0.0
        prec.append(p), rec.append(r), f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return prec, rec, f1


def class_stats(s):
    """``{'precision'|'recall'|'f1': (means per class, stds per class)}`` for one scene.

    Uses the per-fold means / stds that evaluate_folds stored. An older metrics.json that has
    none falls back to the pooled confusion matrix (no std).
    """
    if "class_f1" in s:
        return {k: (s[f"class_{k}"], s.get(f"class_{k}_std") or [None] * len(s[f"class_{k}"]))
                for k in ("precision", "recall", "f1")}
    p, r, f = prf_from_confusion(s.get("confusion_matrix", []))
    return {"precision": (p, [None] * len(p)), "recall": (r, [None] * len(r)),
            "f1": (f, [None] * len(f))}


def macro_stats(s):
    """``{'precision'|'recall'|'f1': (mean, std)}`` headline numbers for one scene."""
    if "f1" in s:
        return {k: (s[k], s.get(f"{k}_std")) for k in ("precision", "recall", "f1")}
    out = {}                                   # older file: average the pooled per-class values
    for k, (means, _) in class_stats(s).items():
        v = [m for m in means if m is not None]
        out[k] = (sum(v) / len(v) if v else None, None)
    return out


def sheet_name(scene, taken):
    """Excel sheet name: <= 31 chars, no []:*?/\\ , and unique within the workbook."""
    base = re.sub(r"[\[\]:*?/\\]", "_", scene)[:31] or "scene"
    name, i = base, 2
    while name.lower() in taken:
        suffix = f"_{i}"
        name, i = base[:31 - len(suffix)] + suffix, i + 1
    taken.add(name.lower())
    return name


# --------------------------------------------------------------------------- #
# Sheets: each is {"rows": [[cell, ...], ...], "bold": {row numbers}, "freeze": bool}
# --------------------------------------------------------------------------- #
def overall_sheet(scored, unscored):
    head = ["scene", "head", "split (train:test)", "evaluation", "folds scored",
            "OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)",
            "feature-recon MSE (aligned)",
            "patches_total", "patches_labeled", "train_tiles", "test_tiles",
            "labeled_train", "labeled_test",
            "original_shape", "kept_shape", "px_removed", "pct_removed",
            "removed_top", "removed_bottom", "removed_left", "removed_right",
            "labeled_px_removed", "label_purity_mean"]
    body = []
    for scene, s in scored:
        sp, t, pf = s.get("split") or {}, s.get("tiling") or {}, s.get("per_fold") or []
        m = macro_stats(s)
        body.append([scene, s.get("classifier"),
                     f"{sp.get('train'):g}:{sp.get('test'):g}" if sp else None,
                     None if not sp else ("cross-validation" if sp.get("cv") else "single split"),
                     f"{s.get('n_folds_scored')}/{s.get('n_folds')}",
                     pm(s.get("overall_accuracy"), s.get("oa_std")),
                     pm(s.get("average_accuracy"), s.get("aa_std")),
                     pm(*m["precision"]), pm(*m["recall"]), pm(*m["f1"]),
                     s.get("mse_aligned"),
                     s.get("patches_total"), s.get("patches_labeled"),
                     mean_of(pf, "train_tiles"), mean_of(pf, "test_tiles"),
                     mean_of(pf, "labeled_train"), mean_of(pf, "labeled_test"),
                     shape_text(t.get("original_shape")), shape_text(t.get("kept_shape")),
                     t.get("removed_px"), t.get("removed_pct"),
                     t.get("removed_top"), t.get("removed_bottom"),
                     t.get("removed_left"), t.get("removed_right"),
                     t.get("labeled_removed_px"), s.get("label_purity_mean")])
    for scene in unscored:
        body.append([scene, "(not scored: no labels)"] + [None] * (len(head) - 2))
    rows = [head] + [[clean(c) for c in r] for r in body]
    notes = [[], ["Notes"], [NOTE_METRICS], [NOTE_STD], [NOTE_PIXELS], [NOTE_TILES],
             ["Each scored benchmark has its own sheet (named after the scene) with per-class "
              "recall / precision / F1, its confusion matrix and its per-fold scores."]]
    bold = {0, len(rows) + 1}
    return {"rows": rows + notes, "bold": bold, "freeze": True}


def scene_sheet(scene, s):
    """One benchmark: headline metrics, per-class metrics, confusion matrix, per-fold scores."""
    rows, bold = [], set()
    n_folds, scored_folds = s.get("n_folds"), s.get("n_folds_scored")
    how = "single split" if n_folds == 1 else f"{scored_folds}/{n_folds} folds scored, mean {PM} std"

    bold.add(len(rows))
    rows.append([f"{scene}  --  {s.get('classifier')} head, {how}"])
    rows.append([])

    # headline numbers ---------------------------------------------------------------------
    m = macro_stats(s)
    bold.add(len(rows))
    rows.append(["metric", "value"])
    rows += [["Overall accuracy (OA)", pm(s.get("overall_accuracy"), s.get("oa_std"))],
             ["Average accuracy (AA)", pm(s.get("average_accuracy"), s.get("aa_std"))],
             ["Precision (macro)", pm(*m["precision"])],
             ["Recall (macro)", pm(*m["recall"])],
             ["F1 (macro)", pm(*m["f1"])],
             ["Feature-recon MSE (aligned)", clean(s.get("mse_aligned"), 6)],
             ["Test tiles scored", s.get("n_scored_tiles")],
             ["Label purity (mean)", clean(s.get("label_purity_mean"))]]
    rows.append([])

    # per-class table ------------------------------------------------------------------------
    cs = class_stats(s)
    ids, support = s.get("class_ids", []), s.get("class_support", [])
    pooled = s.get("class_accuracy", [])
    bold.add(len(rows))
    rows.append(["class id", "test tiles (support)", "Recall", "Precision", "F1",
                 "pooled recall (class accuracy)"])
    for i, cid in enumerate(ids):
        rows.append([cid, support[i] if i < len(support) else None,
                     pm(cs["recall"][0][i], cs["recall"][1][i]),
                     pm(cs["precision"][0][i], cs["precision"][1][i]),
                     pm(cs["f1"][0][i], cs["f1"][1][i]),
                     clean(pooled[i]) if i < len(pooled) else None])
    rows.append(["Recall / Precision / F1: mean " + PM + " std over the folds in which the class has "
                 "test tiles. 'pooled recall' counts every test tile of all folds together."])
    rows.append([])

    # confusion matrix -----------------------------------------------------------------------
    bold.add(len(rows))
    rows.append(["Confusion matrix  (rows = true class, columns = predicted class, "
                 "test tiles pooled over folds)"])
    bold.add(len(rows))
    rows.append(["true \\ predicted"] + ids)
    for cid, line in zip(ids, s.get("confusion_matrix", [])):
        rows.append([cid] + list(line))
    rows.append([])

    # per-fold ---------------------------------------------------------------------------------
    bold.add(len(rows))
    rows.append(["fold", "train_tiles", "test_tiles", "labeled_train", "labeled_test",
                 "OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)",
                 "classes missing from train", "classes missing from test", "skipped because"])
    for r in s.get("per_fold") or []:
        rows.append([clean(c) for c in (
            r.get("fold"), r.get("train_tiles"), r.get("test_tiles"), r.get("labeled_train"),
            r.get("labeled_test"), r.get("oa"), r.get("aa"), r.get("precision"), r.get("recall"),
            r.get("f1"), r.get("missing_in_train") or None, r.get("missing_in_test") or None,
            r.get("skipped"))])
    return {"rows": rows, "bold": bold, "freeze": False}


def run_info_sheet(scored, trial_name):
    head = ["scene", "trial", "model", "weights", "head", "train", "test", "cv (1 = yes)", "seed",
            "patch_size", "generated"]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    body = []
    for scene, s in scored:
        sp = s.get("split") or {}
        body.append([scene, trial_name, s.get("model"), s.get("weights"), s.get("classifier"),
                     sp.get("train"), sp.get("test"), sp.get("cv"), sp.get("seed"),
                     s.get("patch_size"), stamp])
    return {"rows": [head] + [[clean(c) for c in r] for r in body], "bold": {0}, "freeze": True}


def build_sheets(scored, unscored, trial_name):
    sheets = {"Overall": overall_sheet(scored, unscored)}
    taken = {"overall", "run_info"}                   # names the scene sheets must not reuse
    for scene, s in scored:
        sheets[sheet_name(scene, taken)] = scene_sheet(scene, s)
    sheets["run_info"] = run_info_sheet(scored, trial_name)
    return sheets


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
def write_xlsx(sheets, path: Path) -> None:
    import xlsxwriter
    wb = xlsxwriter.Workbook(str(path))
    bold = wb.add_format({"bold": True, "bg_color": "#DCE6F2", "text_wrap": True, "valign": "top"})
    note = wb.add_format({"italic": True})
    for name, sh in sheets.items():
        ws = wb.add_worksheet(name[:31])                      # Excel limits sheet names to 31 chars
        for r, row in enumerate(sh["rows"]):
            for c, v in enumerate(row):
                if v is None:
                    continue
                fmt = bold if r in sh["bold"] else (note if len(row) == 1 and r > 0 else None)
                ws.write(r, c, v, fmt)
        width = max((len(str(row[0])) for row in sh["rows"] if row and len(str(row[0])) < 40), default=12)
        ws.set_column(0, 0, min(max(width + 2, 12), 40))
        ws.set_column(1, 40, 18)                              # wide enough for "0.8123 ± 0.0123"
        if sh.get("freeze"):
            ws.freeze_panes(1, 1)                              # keep header row + scene column visible
    wb.close()


def write_csv(sheets, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:   # BOM so Excel reads the ± sign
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

    # The accuracy metrics of interest, one line per benchmark (the same cells as the Overall sheet).
    if hasattr(sys.stdout, "reconfigure"):         # a cp1252 / ASCII console must not crash on the ± sign
        sys.stdout.reconfigure(errors="replace")
    cols = ["scene", "OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    rows = sheets["Overall"]["rows"]
    idx = [rows[0].index(c) for c in cols]
    table = [[str(r[i]) if r[i] is not None else "-" for i in idx] for r in rows[1:len(scored) + 1]]
    widths = [max(len(c), *(len(r[j]) for r in table)) for j, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in table:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))
    if unscored:
        print(f"(not scored, no labels: {', '.join(unscored)})")


if __name__ == "__main__":
    main()
