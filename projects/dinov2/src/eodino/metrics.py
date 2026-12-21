"""
metrics -- score the road head and draw its reports.

The scoring itself is done in :mod:`eodino.road_decoder` (leave-one-scene-out, per PIXEL);
this module holds what that needs to turn a fold's confusion matrix into numbers and pictures:

  - :func:`load_labels`                   read a per-pixel ground-truth raster,
  - :func:`score_fold` / :func:`summarize_folds`  one fold's OA / AA / macro precision, recall, F1
                                          from its confusion matrix, then the JSON summary,
  - :class:`MseAccumulator`               feature-reconstruction error of the picture panel,
  - :func:`save_report`                   ``metrics.png`` (confusion matrix + per-class recall),
  - :func:`save_loss_plot`                the decoder's training loss, every fold on one plot.
  - :func:`save_scene_loss_plots`         one fold's loss as two pictures: the true per-step loss and
                                          its running (trailing) mean,
  - :func:`save_average_loss_plots`       the same two pictures averaged over every fold.

Reported (see :func:`summarize_folds`):
  - overall accuracy (OA)  : share of test pixels labeled correctly,
  - average accuracy (AA)  : mean of the per-class recalls (rare classes count equally),
  - precision / recall / F1: macro-averaged (every class counts equally), plus the same three per
                             class (``class_precision`` ...). Macro recall equals AA; micro P / R / F1
                             would all equal OA, so only the macro versions are stored (see :func:`_prf`),
  - class accuracy         : per-class recall, pooled over all folds,
  - confusion matrix       : rows = true class, cols = predicted class, summed over folds,
  - feature-reconstruction MSE (:class:`MseAccumulator`): the 3-component feature PCA (as
    RGB, upsampled) compared with the input image, on foreground pixels, in [0,1] units.

Caveat on the MSE: feature-PCA components have arbitrary sign and order, so they are not
aligned with the input PCA channels. ``mse`` is the literal comparison; ``mse_aligned``
first fits the best affine map recon -> input (least squares), which removes that
arbitrariness and is the more interpretable number.

Honesty note: the encoder sees the whole scene (so the validation scene's pixels are visible to it
as context, with no labels), so scores are somewhat optimistic. Compare runs against each other.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

LABEL_EXTS = (".mat", ".npy", ".npz", ".tif", ".tiff", ".png")


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def load_labels(path: str | Path, key: Optional[str] = None) -> np.ndarray:
    """Load a per-pixel GT raster as ``(H, W)`` int64. 0 = unlabeled (ignored)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext == ".npz":
        with np.load(path) as z:
            arr = z[key or list(z.keys())[0]]
    elif ext == ".mat":
        from scipy.io import loadmat  # lazy
        try:
            d = loadmat(path)
        except NotImplementedError as e:  # MATLAB v7.3 is HDF5
            raise RuntimeError(f"{path.name} is MATLAB v7.3 (HDF5); pip install h5py "
                               "and re-save as v7, or export the GT to .npy") from e
        cands = {k: v for k, v in d.items()
                 if not k.startswith("__") and getattr(v, "ndim", 0) == 2
                 and np.issubdtype(v.dtype, np.number)}
        if key is None:
            if len(cands) != 1:
                raise ValueError(f"{path.name}: pass --label-key, 2-D numeric arrays: "
                                 f"{sorted(cands)}")
            key = next(iter(cands))
        arr = d[key]
    else:
        from PIL import Image  # lazy
        arr = np.asarray(Image.open(path))
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2-D label raster, got {arr.shape}")
    return np.rint(arr).astype(np.int64)


# --------------------------------------------------------------------------- #
# Reconstruction MSE (no labels needed)
# --------------------------------------------------------------------------- #
class MseAccumulator:
    """Running feature-reconstruction error, summed over every image it is shown."""

    def __init__(self):
        self._sse = self._sse_aligned = 0.0   # sums of squared errors
        self._n = 0                           # number of values compared

    def add_reconstruction(self, recon: np.ndarray, image: np.ndarray, valid: np.ndarray) -> None:
        """``recon``/``image``: ``(H,W,3)`` uint8; ``valid``: ``(H,W)`` bool (real data)."""
        if not valid.any():
            return
        r = recon[valid].astype(np.float64) / 255.0       # (n_pixels, 3) in [0, 1]
        t = image[valid].astype(np.float64) / 255.0
        self._sse += float(((r - t) ** 2).sum())
        # Best affine map recon -> image (least squares), to undo arbitrary PC sign/order.
        A = np.concatenate([r, np.ones((len(r), 1))], axis=1)
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
        self._sse_aligned += float(((A @ coef - t) ** 2).sum())
        self._n += t.size

    def summary(self) -> dict:
        nan = float("nan")
        return {"mse": self._sse / self._n if self._n else nan,
                "mse_aligned": self._sse_aligned / self._n if self._n else nan}


# --------------------------------------------------------------------------- #
# Scoring one fold
# --------------------------------------------------------------------------- #
def _accuracies(cm: np.ndarray) -> tuple[np.ndarray, float, float]:
    """From a confusion matrix: per-class recall, overall accuracy, average accuracy."""
    support = cm.sum(axis=1) # Gather total num of true classes
    with np.errstate(invalid="ignore", divide="ignore"): # 0/0 -> nan (class absent)
        per_class = np.where(support > 0, np.diag(cm) / support, np.nan)
    total = cm.sum() # Total number of classes evaluated
    oa = float(np.trace(cm) / total) if total else float("nan") # "predictive" accuracy
    aa = float(np.nanmean(per_class)) if total else float("nan") # average "predictive" accuracy
    return per_class, oa, aa
#per class? per total? How does it handle imbalance?


def _prf(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From a confusion matrix (rows = true, cols = predicted): per-class precision, recall, F1.

    * recall    = TP / (tiles that ARE this class)        -- "of the real ones, how many found"
    * precision = TP / (tiles the head CALLED this class)  -- "of the ones it called, how many right"
    * F1        = 2PR / (P + R)                            -- harmonic mean of the two

    A class with no true tiles in ``cm`` is NaN in all three (nothing to score it on). A class
    that has true tiles but was never predicted gets precision 0 and F1 0 (the head failed it),
    not NaN, so missing a class is penalised rather than ignored.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)                       # true tiles per class
    called = cm.sum(axis=0)                        # tiles predicted as each class
    present = support > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(present, tp / support, np.nan)
        precision = np.where(present, np.where(called > 0, tp / called, 0.0), np.nan)
        denom = precision + recall
        f1 = np.where(present, np.where(denom > 0, 2 * precision * recall / denom, 0.0), np.nan)
    return precision, recall, f1


def _spread(values: list[np.ndarray]) -> tuple[list, list]:
    """Per-class mean and population std over folds, ignoring folds where a class is absent.

    ``values`` is one array per scored fold, each of length n_classes (NaN = class absent from
    that fold's test tiles). Returns two JSON-friendly lists; the std entry is ``None`` unless
    the class was scored in at least two folds (mirrors ``oa_std`` being ``None`` for one fold).
    """
    mean, std = [], []
    for col in np.vstack(values).T:                             # one column per class
        v = col[~np.isnan(col)]                                 # the folds that scored this class
        mean.append(float(v.mean()) if len(v) else None)
        std.append(float(v.std()) if len(v) > 1 else None)      # np.std = population std, like oa_std
    return mean, std


def score_fold(rec: dict, cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill one fold record's OA / AA / macro precision, recall, F1 from its confusion matrix.

    Returns the per-class ``(precision, recall, f1)`` arrays, which :func:`summarize_folds`
    needs for the per-class mean / std. Called by :mod:`eodino.road_decoder` for every fold.
    """
    _, rec["oa"], rec["aa"] = _accuracies(cm)
    prec, rec_, f1 = _prf(cm)
    # Macro = plain mean over the classes present in this fold's test set. Macro recall
    # is the same number as AA; micro precision / recall / F1 all equal OA (single label).
    rec["precision"], rec["recall"], rec["f1"] = (float(np.nanmean(v)) for v in (prec, rec_, f1))
    return prec, rec_, f1


def summarize_folds(head: str, class_ids: list[int], confusion: np.ndarray, per_fold: list[dict],
                    fold_prf: list, oas: list[float], aas: list[float], n_folds: int) -> dict:
    """The JSON-friendly summary written to ``metrics.json``, from what the fold loop collected.

    ``confusion`` is pooled over the scored folds; ``per_fold`` has one record per fold
    (skipped ones included); ``fold_prf`` / ``oas`` / ``aas`` hold one entry per SCORED fold.
    """
    if not oas:
        raise ValueError("no fold could be scored (every fold was skipped); see per-fold reasons: "
                         + "; ".join(f"fold {r['fold']}: {r['skipped']}" for r in per_fold))

    per_class, _, _ = _accuracies(confusion)
    support = confusion.sum(axis=1)
    multi = len(oas) > 1
    scored = [r for r in per_fold if not r["skipped"]]
    macro = {}                                         # precision / recall / f1: mean + std over folds
    for key in ("precision", "recall", "f1"):
        vals = [r[key] for r in scored]
        macro[key] = float(np.mean(vals))
        macro[f"{key}_std"] = float(np.std(vals)) if multi else None
    by_class = {}                                      # same, per class (folds where it is absent are skipped)
    for i, key in enumerate(("precision", "recall", "f1")):
        by_class[f"class_{key}"], by_class[f"class_{key}_std"] = _spread([f[i] for f in fold_prf])
    return {
        "classifier": head,
        "overall_accuracy": float(np.mean(oas)),
        "average_accuracy": float(np.nanmean(aas)),
        "oa_std": float(np.std(oas)) if multi else None,
        "aa_std": float(np.nanstd(aas)) if multi else None,
        **macro,
        **by_class,
        "per_fold": per_fold,
        "n_folds": n_folds,
        "n_folds_scored": len(oas),
        "class_ids": class_ids,
        "class_accuracy": [None if np.isnan(a) else float(a) for a in per_class],
        "class_support": support.tolist(),
        "confusion_matrix": confusion.tolist(),
        "n_scored_tiles": int(confusion.sum()),
    }


# --------------------------------------------------------------------------- #
# Report (standalone image + json)
# --------------------------------------------------------------------------- #
# Reference palette (dataviz skill): light surface, ink tokens, blue sequential ramp.
_SURFACE, _INK, _INK2, _GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
_BLUE = "#2a78d6"
_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _pm(mean: float, std: Optional[float]) -> str:
    """'71.2% ± 1.3%' (or just '71.2%' when there is no spread, i.e. a single fold)."""
    return f"{mean:.1%}" if std is None else f"{mean:.1%} ± {std:.1%}"


def _pm_pct(mean: float, std: Optional[float]) -> str:
    """'85% ± 12%' at whole-percent precision (bar labels), or '85%' without a spread."""
    return f"{mean:.0%}" if std is None else f"{mean:.0%} ± {std:.0%}"


def _fit_text(fig, t, max_px: float, min_size: float = 7.0) -> None:
    """Shrink text ``t`` (in 0.5 pt steps) until it is no wider than ``max_px`` pixels, so it cannot
    run into its neighbour. It stops at ``min_size``; nothing is ever cut or wrapped."""
    r = fig.canvas.get_renderer()
    while t.get_window_extent(r).width > max_px and t.get_fontsize() > min_size:
        t.set_fontsize(t.get_fontsize() - 0.5)


def save_report(summary: dict, out_dir: str | Path, title: str = "", subtitle: Optional[str] = None,
                stem: str = "metrics") -> Path:
    """Write ``<stem>.json`` (the full summary) and ``<stem>.png`` (one-page figure) into ``out_dir``.

    ``stem`` defaults to ``metrics``. Headline cells that carry a spread show ``mean ± std`` as
    percentages (the std is across folds, so a single-fold summary shows just the mean). A summary
    over several folds also draws the class bars as the mean over folds, with their ± std.
    ``subtitle`` is the grey line under the title; it defaults to the head and evaluation scheme,
    which are metadata and so are not a headline cell (a long value there ran into its neighbour).
    """
    import matplotlib
    matplotlib.use("Agg")                       # draw to files; no window needed
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=2))

    ids = summary["class_ids"]
    n = len(ids)
    conf = np.array(summary["confusion_matrix"], dtype=float)
    rowsum = conf.sum(axis=1, keepdims=True)
    norm = np.divide(conf, rowsum, out=np.zeros_like(conf), where=rowsum > 0)   # rows sum to 1
    folds = summary["n_folds"]
    multi = folds > 1 and bool(summary.get("class_recall"))       # several folds: bars = mean over folds
    if multi:
        acc = np.array([np.nan if a is None else a for a in summary["class_recall"]])
        acc_sd = list(summary.get("class_recall_std") or [None] * n)
    else:
        acc = np.array([np.nan if a is None else a for a in summary["class_accuracy"]])
        acc_sd = [None] * n
    labels = [str(c) for c in summary.get("class_names") or ids]
    split = summary.get("evaluation") or ("1 split" if folds == 1 else f"{folds}-fold CV")
    unit = "pixels" if summary.get("metric_unit") == "pixel" else "tiles"
    if subtitle is None:
        subtitle = f"{summary['classifier']} head  ·  {split}" + (f"  ·  mean ± std over {folds} folds" if folds > 1 else "")

    fig = plt.figure(figsize=(13, 6.6), facecolor=_SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1], width_ratios=[1.15, 1],
                          left=0.06, right=0.97, top=0.865, bottom=0.10, hspace=0.34, wspace=0.28)
    fig.suptitle(title or "Road-detection metrics", x=0.06, y=0.985, ha="left",
                 fontsize=13, color=_INK, fontweight="bold")
    fig.text(0.06, 0.93, subtitle, ha="left", va="top", fontsize=10, color=_INK2)

    # headline figures -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    kpis = [
        ("Overall accuracy", _pm(summary["overall_accuracy"], summary.get("oa_std"))),
        ("Average class accuracy", _pm(summary["average_accuracy"], summary.get("aa_std"))),
        ("F1 (macro)", _pm(summary["f1"], summary.get("f1_std"))),
        (f"Validation {unit} scored", f"{summary['n_scored_px' if unit == 'pixels' else 'n_scored_tiles']:,}"),
        ("Feature-recon MSE (aligned)", f"{summary['mse_aligned']:.4f}"),
    ]
    fig.canvas.draw()                                             # a renderer, to measure the text
    col_px = ax.get_window_extent().width / len(kpis)             # one headline cell's width
    for j, (name, val) in enumerate(kpis):
        x = j / len(kpis)
        for y, s, size, kw in ((0.95, val, 15, {"fontweight": "bold", "color": _INK}),
                               (0.20, name, 9.5, {"color": _INK2})):
            _fit_text(fig, ax.text(x, y, s, transform=ax.transAxes, fontsize=size, va="top", **kw),
                      0.92 * col_px)                              # leave a gutter before the next cell

    # confusion matrix (row-normalized colour; counts in the JSON) -------------
    ax = fig.add_subplot(gs[1, 0], facecolor=_SURFACE)
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel(f"Predicted class ({summary['classifier']} head)", color=_INK2, fontsize=9.5)
    ax.set_ylabel("True class", color=_INK2, fontsize=9.5)
    ax.set_title("Confusion matrix (share of each true class)", loc="left",
                 color=_INK, fontsize=11)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 12:                                 # print the percentages when they fit
        for i in range(n):
            for j in range(n):
                if norm[i, j] >= 0.005:
                    ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.5 else _INK)

    # per-class accuracy --------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1], facecolor=_SURFACE)
    y = np.arange(n)
    ax.barh(y, np.nan_to_num(acc), height=0.6, color=_BLUE)
    ax.set_yticks(y, [f"{l}  (n={s:,})" for l, s in zip(labels, summary["class_support"])])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.3 if multi else 1.12)                       # room for "85% ± 12%" after a full bar
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.axvline(summary["overall_accuracy"], color=_INK2, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(n - 0.15, -0.5)                                   # a strip under the last bar for the label
    ax.text(summary["overall_accuracy"], 0.01, "overall", color=_INK2, fontsize=8, ha="center", va="bottom",
            transform=ax.get_xaxis_transform(),                   # inside the axes: above them it reached the headline row
            bbox=dict(fc=_SURFACE, ec="none", pad=1.5))
    ax.set_title("Class accuracy (recall" + (", mean ± std over folds)" if multi else
                                              ", pooled over folds)" if folds > 1 else ")"),
                 loc="left", color=_INK, fontsize=11)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    ax.grid(axis="x", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    for yi, a, sd in zip(y, acc, acc_sd):
        ax.text((0 if np.isnan(a) else a) + 0.015, yi, "no samples" if np.isnan(a) else _pm_pct(a, sd),
                va="center", fontsize=8.5, color=_INK2)

    path = out / f"{stem}.png"
    fig.savefig(path, dpi=160, facecolor=_SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Training-loss plot (the --head road decoder records one loss per optimizer step)
# --------------------------------------------------------------------------- #
# Categorical slots 1-8 in their fixed order (dataviz reference palette, light mode). A fold keeps
# its slot whatever the others do. With more than 8 folds nothing is cycled: see save_loss_plot.
_CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _trailing_mean(v: np.ndarray, w: int) -> np.ndarray:
    """Mean of the last ``w`` values at every position (fewer at the start, so no length is lost)."""
    c = np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)])
    i = np.arange(len(v))
    lo = np.maximum(0, i - w + 1)
    return (c[i + 1] - c[lo]) / (i + 1 - lo)


def _spread_labels(y: list[float], min_gap: float) -> list[float]:
    """Move direct-label heights apart so none is closer than ``min_gap`` (order is kept)."""
    order = sorted(range(len(y)), key=lambda j: y[j])
    out = list(y)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + min_gap)
    return out


def _fold_label(fold) -> str:
    """'Fold 3' for a fold NUMBER, the name itself for a fold that is named (e.g. a validation scene)."""
    return f"Fold {fold}" if isinstance(fold, (int, np.integer)) else str(fold)


def save_loss_plot(per_fold: list[dict], out_path: str | Path, title: str = "",
                   ylabel: str = "Training loss (weighted BCE)", key: str = "loss_curve",
                   every: int = 1) -> Optional[Path]:
    """Draw every cross-validation fold's training-loss curve on ONE set of axes; return the PNG path.

    ``per_fold`` is the ``per_fold`` list of a metrics summary; a record contributes a curve when it
    has a non-empty ``loss_curve`` (a skipped fold has ``None``). Returns ``None`` when no fold has
    one (e.g. the tile heads, which do not record a loss), writing nothing.

    Per fold: the raw per-step loss (thin, faint: each step is one whole training scene, so it jumps
    with which scene it was) under a trailing-mean line (the trend to read). Up to 8 folds each takes one categorical
    colour, in order, with a legend (and, up to 4, a label at the line end). Past 8 folds there are
    not enough distinguishable hues and none is cycled: every curve is drawn in one neutral grey and
    the folds that end HIGHEST (the ones worth a look) are drawn in colour and named. A fold keeps its
    colour whatever the others do.

    ``key`` picks which curve of each record is drawn and ``every`` is the number of optimizer steps
    between its points: the default draws the per-step training loss; ``key="val_loss_curve", every=4``
    draws the validation loss scored every 4th step (x is always the optimizer step; the trailing mean
    then runs over points, not steps, and the subtitle says so).
    """
    curves = [(r.get("fold", i + 1), np.asarray(r[key], dtype=np.float64))
              for i, r in enumerate(per_fold) if r.get(key)]
    if not curves:
        return None
    every = max(int(every), 1)
    what = "step" if every == 1 else f"evaluation (every {every} steps)"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_pts = max(len(v) for _, v in curves)
    steps = n_pts * every                                      # x extent, in optimizer steps
    win = max(1, n_pts // 15)                                  # ~7% of the run
    many = len(curves) > len(_CAT)
    ends = [float(_trailing_mean(v, win)[-1]) for _, v in curves]
    if many:                                                   # grey context + the highest-ending folds in colour
        top = sorted(range(len(curves)), key=lambda j: -ends[j])[:3]
        colors = [_CAT[top.index(j)] if j in top else "#9a9993" for j in range(len(curves))]
    else:
        top = list(range(len(curves)))
        colors = _CAT[:len(curves)]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=_SURFACE)
    labelled = len(top) <= 4 and not many                      # direct labels at the line ends need a right margin
    longest = max((len(_fold_label(f)) for f, _ in curves), default=6)
    right = (0.97 - min(0.30, 0.0075 * longest + 0.03)) if labelled else 0.97     # room for the longest label
    fig.subplots_adjust(left=0.085, right=right, top=0.83, bottom=0.14)
    ax.set_facecolor(_SURFACE)
    smooth_end = ends
    order = sorted(range(len(curves)), key=lambda j: j in top)    # draw the highlighted folds LAST (on top)
    for j in order:
        (fold, v), c = curves[j], colors[j]
        x = np.arange(1, len(v) + 1) * every
        hot = j in top
        ax.plot(x, v, color=c, lw=0.8, alpha=0.28 if hot else 0.14, solid_capstyle="round")   # raw, every point
        ax.plot(x, _trailing_mean(v, win), color=c, lw=2.0 if hot else 1.2, alpha=1.0 if hot else 0.8,
                solid_capstyle="round", label=_fold_label(fold) if hot else None)
    ax.set_ylim(0, float(max(v.max() for _, v in curves)) * 1.05)          # the true max: never clip a step
    ax.set_xlim(1, max(steps, 2))                              # a 1-step curve would give identical limits
    if len(top) <= 4 and not many:                             # direct labels at the line ends (the legend names them otherwise)
        idx = sorted(top, key=lambda j: j)
        ys = _spread_labels([smooth_end[j] for j in idx], 0.055 * ax.get_ylim()[1])
        for j, y1 in zip(idx, ys):
            (fold, v), c, y0 = curves[j], colors[j], smooth_end[j]
            ax.annotate(_fold_label(fold), xy=(len(v) * every, y0), xytext=(steps * 1.015, y1), color=_INK,
                        fontsize=9, va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.8, shrinkA=0, shrinkB=0)
                        if abs(y1 - y0) > 0.02 * ax.get_ylim()[1] else None)
    ax.set_xlabel("Optimizer step", color=_INK2, fontsize=9.5)
    ax.set_ylabel(ylabel, color=_INK2, fontsize=9.5)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for name, s in ax.spines.items():
        s.set_visible(name == "bottom")
        s.set_color(_GRID)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=1 if len(top) <= 4 else 2,
                    handlelength=1.6, labelcolor=_INK, title=None)
    for h in leg.legend_handles:
        h.set_linewidth(2.0)
    fig.text(0.085, 0.955, title or "Decoder training loss", ha="left", va="top", fontsize=13,
             color=_INK, fontweight="bold")
    sub = (f"One curve per fold ({len(curves)}): coloured = the {len(top)} that end highest, grey = the rest.\n"
           if many else f"One curve per fold ({len(curves)}).\n")
    unit = ("step" if every == 1 else "evaluation") + ("" if win == 1 else "s")
    fig.text(0.085, 0.915, sub + f"Bold = trailing mean over {win} {unit}; faint = every {what}.",
             ha="left", va="top", fontsize=9.5, color=_INK2, linespacing=1.5)
    fig.savefig(out, dpi=160, facecolor=_SURFACE)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# One fold's loss, and the average over folds: each as a TRUE (per-step) plot and a RUNNING-MEAN plot
# --------------------------------------------------------------------------- #
_BLUE, _GREY = _CAT[0], "#9a9993"       # series slot 1 (one fold / the mean), neutral for the folds' spread


def _running_window(steps: int) -> int:
    """Width of the trailing mean: ~7% of the run, the same rule save_loss_plot uses."""
    return max(1, steps // 15)


def _draw_loss(ax, y: np.ndarray, color: str, lw: float, label: str | None = None, band=None):
    x = np.arange(1, len(y) + 1)
    if band is not None:        # the spread takes the colour of its own line: pale and a little see-through
        ax.fill_between(x, band[0], band[1], color=color, alpha=0.2, lw=0, label="min to max across folds")
    ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", label=label)


def _loss_axes(title: str, subtitle: str, ylabel: str, steps: int, ymax: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=_SURFACE)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.83, bottom=0.14)
    ax.set_facecolor(_SURFACE)
    ax.set_ylim(0, ymax * 1.05)
    ax.set_xlim(1, max(steps, 2))
    ax.set_xlabel("Optimizer step", color=_INK2, fontsize=9.5)
    ax.set_ylabel(ylabel, color=_INK2, fontsize=9.5)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for name, sp in ax.spines.items():
        sp.set_visible(name == "bottom")
        sp.set_color(_GRID)
    fig.text(0.085, 0.955, title, ha="left", va="top", fontsize=13, color=_INK, fontweight="bold")
    fig.text(0.085, 0.915, subtitle, ha="left", va="top", fontsize=9.5, color=_INK2, linespacing=1.5)
    return fig, ax


def save_scene_loss_plots(loss_curve, out_dir: str | Path, scene: str = "",
                          steps_per_epoch: int | None = None) -> dict[str, Path]:
    """Write ONE fold's training loss as two PNGs in ``out_dir``; returns ``{"true": path, "running": path}``.

    ``loss_curve_true.png``     the loss of every optimizer step, as recorded (no smoothing);
    ``loss_curve_running.png``  the trailing mean of that same curve (window = ~7% of the run, named in
                                the subtitle). The first points average fewer steps, so no length is lost.
    ``steps_per_epoch`` (the number of train scenes) only adds a note to the subtitle; it does not change
    the curve. Returns ``{}`` and writes nothing when there is no curve (a skipped fold).
    """
    if loss_curve is None or len(loss_curve) == 0:
        return {}
    v = np.asarray(loss_curve, dtype=np.float64)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    win = _running_window(len(v))
    note = f" ({steps_per_epoch} steps per epoch)" if steps_per_epoch else ""
    name = f" -- {scene}" if scene else ""
    paths = {}
    for kind, y, title, sub, lw in (
            ("true", v, f"Training loss, every step{name}",
             f"Validation fold{name}. One point per optimizer step{note}: the loss of one whole training scene.", 1.2),
            ("running", _trailing_mean(v, win), f"Training loss, running mean{name}",
             f"Validation fold{name}. Trailing mean of the true loss over the last {win} steps{note}.", 2.0)):
        fig, ax = _loss_axes(title, sub, "Training loss (weighted BCE)", len(v), float(y.max()))
        _draw_loss(ax, y, _BLUE, lw)
        p = out / f"loss_curve_{kind}.png"
        fig.savefig(p, dpi=160, facecolor=_SURFACE)
        import matplotlib.pyplot as plt
        plt.close(fig)
        paths[kind] = p
    return paths


def save_average_loss_plots(per_fold: list[dict], out_dir: str | Path, title_note: str = "") -> dict[str, Path]:
    """Average the folds' loss curves, step by step, and write two PNGs in ``out_dir``.

    ``loss_average_true.png``     the mean over folds of the TRUE per-step loss, with a grey band from the
                                  lowest to the highest fold at each step;
    ``loss_average_running.png``  the mean over folds of each fold's RUNNING mean (so it is the average of
                                  the smoothed curves, not a smoothing of the average), same band.
    Every fold must have the same number of steps, because the average is taken step by step; a mismatch
    raises ``ValueError`` and nothing is trimmed or padded. Folds without a curve (skipped) are left out and
    counted in the subtitle. Returns ``{}`` when no fold has a curve.
    """
    curves = [np.asarray(r["loss_curve"], dtype=np.float64) for r in per_fold if r.get("loss_curve")]
    skipped = len(per_fold) - len(curves)
    if not curves:
        return {}
    steps = {len(c) for c in curves}
    if len(steps) != 1:
        raise ValueError(f"cannot average loss curves of different lengths: {sorted(steps)}")
    n = steps.pop()
    win = _running_window(n)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = len(curves)
    extra = f" ({skipped} skipped fold(s) left out)" if skipped else ""
    paths = {}
    for kind, stack, title, sub, lw in (
            ("true", np.stack(curves), "Average training loss over folds, every step",
             f"Mean over {k} folds of the true per-step loss{extra}. Band = lowest to highest fold at each step.", 1.2),
            ("running", np.stack([_trailing_mean(c, win) for c in curves]), "Average training loss over folds, running mean",
             f"Mean over {k} folds of each fold's trailing mean (last {win} steps){extra}. "
             "Band = lowest to highest fold.", 2.0)):
        mean = stack.mean(axis=0)
        lo, hi = stack.min(axis=0), stack.max(axis=0)
        fig, ax = _loss_axes(title + (f" -- {title_note}" if title_note else ""), sub, "Training loss (weighted BCE)",
                             n, float(hi.max()))
        _draw_loss(ax, mean, _BLUE, lw, label=f"mean of {k} folds", band=(lo, hi))
        leg = ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=_INK, handlelength=1.6)
        for h in leg.legend_handles:
            h.set_linewidth(2.0)
        p = out / f"loss_average_{kind}.png"
        fig.savefig(p, dpi=160, facecolor=_SURFACE)
        import matplotlib.pyplot as plt
        plt.close(fig)
        paths[kind] = p
    return paths
