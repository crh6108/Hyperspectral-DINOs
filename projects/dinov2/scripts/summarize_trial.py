"""
Collect every scene's metrics.json under a trial folder into ONE Excel workbook.

  python scripts/summarize_trial.py outputs/ots_inf_mlp_ps14_v1
  # -> outputs/ots_inf_mlp_ps14_v1/ots_inf_mlp_ps14_v1.xlsx

The run is leave-one-scene-out: each scene is one FOLD, scored by a decoder trained on the other
scenes. One sheet per benchmark, plus an overview sheet and a run-info sheet:

  Overall      one row per validation scene: OA, AA, precision, recall, F1, feature-reconstruction
               MSE, pixel counts, pixels removed by cropping -- and a last row "MEAN over N scenes"
               with each metric as "mean ± std" ACROSS the validation scenes (the LOSO headline)
  <Scene>      one sheet PER validation scene: its headline numbers, per-class (not-road / road)
               recall / precision / F1, the confusion matrix, and its fold record
  run_info     model, weights, head, evaluation scheme, seed, patch size

A standard deviation sits in the SAME cell as its mean ("0.8123 ± 0.0123"), so those cells
are text, not numbers. A single scene is a single fold and has no spread, so its cells show the
bare value; the std appears only in the MEAN row.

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
NOTE_TILES = ("train_px / test_px count LABELED pixels: the pixels of the other scenes the decoder was "
              "trained on, and the validation scene's own labeled pixels it is scored on.")
NOTE_METRICS = ("OA = overall accuracy (share of test pixels correct). Recall = of the pixels that ARE "
                "a class, the share found; Precision = of the pixels the decoder CALLED a class, the "
                "share that really are; F1 = harmonic mean of the two. Precision / Recall / F1 here "
                "are MACRO averages over the two classes (not-road, road), so the rare road class "
                "counts as much as the common one: macro recall is the same number as AA. "
                "Micro-averaged precision / recall / F1 all equal OA for single-label pixels.")
NOTE_STD = (f"'a {PM} b' = mean {PM} standard deviation across the validation scenes (population std; "
            "MEAN row only). A single scene is one fold and has no spread, so it shows the bare value.")
NOTE_LOSO = ("Leave-one-scene-out: each row is scored by a decoder trained on the OTHER scenes, never on "
             "the row's own scene. Every scene has its own 3-channel PCA, so the pixel branch faces a "
             "domain shift on the validation scene.")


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

    Uses the per-class means / stds that metrics.summarize_folds stored. An older metrics.json that has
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
def mean_std(vals):
    """``(mean, population std)`` of the numbers in ``vals`` (``None`` / NaN skipped); std is None for < 2."""
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None, None
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) if len(v) > 1 else None)


def loso_mean_row(scored, head):
    """The 'MEAN over N scenes' row of the Overall sheet: each metric as ``mean ± std`` across scenes."""
    if len(scored) < 2:
        return None
    cols = {"OA": lambda s: s.get("overall_accuracy"), "AA": lambda s: s.get("average_accuracy"),
            "Precision (macro)": lambda s: macro_stats(s)["precision"][0],
            "Recall (macro)": lambda s: macro_stats(s)["recall"][0],
            "F1 (macro)": lambda s: macro_stats(s)["f1"][0],
            "feature-recon MSE (aligned)": lambda s: s.get("mse_aligned")}
    row = [None] * len(head)
    row[0] = f"MEAN over {len(scored)} scenes"
    row[head.index("evaluation")] = "leave-one-scene-out"
    for col, get_v in cols.items():
        m, sd = mean_std([get_v(s) for _, s in scored])
        row[head.index(col)] = clean(m, 6) if col.startswith("feature") else pm(m, sd)
    return row


def overall_sheet(scored, unscored):
    head = ["scene", "head", "road class", "evaluation", "folds scored",
            "OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)",
            "feature-recon MSE (aligned)",
            "patches_total", "train scenes", "train_px", "test_px",
            "original_shape", "kept_shape", "px_removed", "pct_removed",
            "removed_top", "removed_bottom", "removed_left", "removed_right",
            "labeled_px_removed", "label_purity_mean"]
    body = []
    for scene, s in scored:
        sp, t, pf = s.get("split") or {}, s.get("tiling") or {}, s.get("per_fold") or []
        m = macro_stats(s)
        body.append([scene, s.get("classifier"), s.get("road_class"), s.get("evaluation"),
                     f"{s.get('n_folds_scored')}/{s.get('n_folds')}",
                     pm(s.get("overall_accuracy"), s.get("oa_std")),
                     pm(s.get("average_accuracy"), s.get("aa_std")),
                     pm(*m["precision"]), pm(*m["recall"]), pm(*m["f1"]),
                     s.get("mse_aligned"),
                     s.get("patches_total"), len(sp.get("train_scenes") or []) or None,
                     mean_of(pf, "train_px"), mean_of(pf, "test_px"),
                     shape_text(t.get("original_shape")), shape_text(t.get("kept_shape")),
                     t.get("removed_px"), t.get("removed_pct"),
                     t.get("removed_top"), t.get("removed_bottom"),
                     t.get("removed_left"), t.get("removed_right"),
                     t.get("labeled_removed_px")])
    for scene in unscored:
        body.append([scene, "(not scored: no labels)"] + [None] * (len(head) - 2))
    rows = [head] + [[clean(c) for c in r] for r in body]
    mean_row = loso_mean_row(scored, head)
    bold = {0, len(rows) + 1}
    if mean_row:
        bold.add(len(rows))                                  # the MEAN row is the last one before the notes
        rows.append(mean_row)
        bold.add(len(rows) + 1)
    notes = [[], ["Notes"], [NOTE_LOSO], [NOTE_METRICS], [NOTE_STD], [NOTE_PIXELS], [NOTE_TILES],
             ["Each scored scene has its own sheet (named after the scene) with per-class "
              "recall / precision / F1, its confusion matrix and its fold record."]]
    return {"rows": rows + notes, "bold": bold, "freeze": True}


def scene_sheet(scene, s):
    """One benchmark: headline metrics, per-class metrics, confusion matrix, per-fold scores."""
    rows, bold = [], set()
    n_folds, scored_folds = s.get("n_folds"), s.get("n_folds_scored")
    how = (f"validation scene, trained on the other scenes ({s.get('evaluation')})" if s.get("evaluation")
           else ("single split" if n_folds == 1 else f"{scored_folds}/{n_folds} folds scored, mean {PM} std"))
    unit = "pixels" if s.get("metric_unit") == "pixel" else "tiles"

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
             [f"Test {unit} scored", s.get("n_scored_px") if unit == "pixels" else s.get("n_scored_tiles")]]
    rows.append([])

    # per-class table ------------------------------------------------------------------------
    cs = class_stats(s)
    ids, support = s.get("class_ids", []), s.get("class_support", [])
    pooled = s.get("class_accuracy", [])
    bold.add(len(rows))
    rows.append(["class id", f"test {unit} (support)", "Recall", "Precision", "F1",
                 "pooled recall (class accuracy)"])
    for i, cid in enumerate(ids):
        rows.append([cid, support[i] if i < len(support) else None,
                     pm(cs["recall"][0][i], cs["recall"][1][i]),
                     pm(cs["precision"][0][i], cs["precision"][1][i]),
                     pm(cs["f1"][0][i], cs["f1"][1][i]),
                     clean(pooled[i]) if i < len(pooled) else None])
    rows.append(["Recall / Precision / F1 of this scene's fold (class 0 = labeled not-road, "
                 "the other id = this scene's road class). 'pooled recall' is the same number for one fold."])
    rows.append([])

    # confusion matrix -----------------------------------------------------------------------
    bold.add(len(rows))
    rows.append(["Confusion matrix  (rows = true class, columns = predicted class, "
                 f"test {unit} of this fold)"])
    bold.add(len(rows))
    rows.append(["true \\ predicted"] + ids)
    for cid, line in zip(ids, s.get("confusion_matrix", [])):
        rows.append([cid] + list(line))
    rows.append([])

    # per-fold ---------------------------------------------------------------------------------
    bold.add(len(rows))
    rows.append(["fold", "validation scene", "train_px", "test_px", "road px (train)", "road px (test)",
                 "OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)",
                 "classes missing from train", "classes missing from test", "skipped because"])
    for r in s.get("per_fold") or []:
        rows.append([clean(c) for c in (
            r.get("fold"), r.get("held_out"), r.get("train_px"), r.get("test_px"),
            r.get("road_px_train"), r.get("road_px_test"), r.get("oa"), r.get("aa"),
            r.get("precision"), r.get("recall"), r.get("f1"),
            r.get("missing_in_train") or None, r.get("missing_in_test") or None, r.get("skipped"))])
    return {"rows": rows, "bold": bold, "freeze": False}


def run_info_sheet(scored, trial_name):
    head = ["scene", "trial", "model", "weights", "head", "evaluation", "train scenes", "seed",
            "patch_size", "generated"]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    body = []
    for scene, s in scored:
        sp = s.get("split") or {}
        body.append([scene, trial_name, s.get("model"), s.get("weights"), s.get("classifier"),
                     s.get("evaluation"), len(sp.get("train_scenes") or []) or None, sp.get("seed"),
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
    n_rows = len(scored) + (1 if len(scored) > 1 else 0)                    # the scenes + the MEAN row
    table = [[str(r[i]) if r[i] is not None else "-" for i in idx] for r in rows[1:1 + n_rows]]
    widths = [max(len(c), *(len(r[j]) for r in table)) for j, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in table:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))
    if unscored:
        print(f"(not scored, no labels: {', '.join(unscored)})")


if __name__ == "__main__":
    main()
