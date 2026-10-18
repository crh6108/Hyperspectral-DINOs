"""
metrics — quantitative evaluation of the KMeans segmentation against GT labels.

The qualitative pipeline (:mod:`eodino.feature_pca`) has no notion of class
identity: KMeans cluster IDs are arbitrary and re-drawn per tile. To score it we

  1. cluster each tile's foreground patch embeddings into ``k = n_classes`` groups,
  2. map clusters -> classes with the Hungarian algorithm (maximizes agreement,
     fit PER TILE because cluster IDs are not consistent across tiles),
  3. accumulate one confusion matrix over all labeled pixels.

Reported (see :meth:`MetricsAccumulator.summary`):
  - overall accuracy          : trace(C) / sum(C)
  - class accuracy            : per-class recall, plus their mean (average accuracy)
  - confusion matrix          : rows = true class, cols = matched-cluster class
  - feature-reconstruction MSE: the 3-comp feature PCA (as RGB, upsampled) vs the
                                input PCA tile, on foreground pixels, in [0,1] units.

Caveat on the MSE: feature-PCA components have arbitrary sign and order, so they
are not aligned with the input PCA channels. ``mse`` is the literal comparison;
``mse_aligned`` first fits the best per-tile affine map recon -> input (least
squares), which removes that arbitrariness and is the more interpretable number.

Hungarian matching is optimistic (it picks the best labeling after seeing GT), so
treat OA as an upper bound on unsupervised separability, not a deployable score.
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


def find_label_files(labels: str | Path) -> dict[str, Path]:
    """``{tile stem: label file}``. A single file is keyed ``"*"`` (whole scene)."""
    p = Path(labels)
    if p.is_file():
        return {"*": p}
    return {f.stem: f for f in sorted(p.rglob("*")) if f.suffix.lower() in LABEL_EXTS}


def resize_nearest(arr: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a 2-D label/cluster map (no interpolation)."""
    h, w = hw
    ys = np.arange(h) * arr.shape[0] // h
    xs = np.arange(w) * arr.shape[1] // w
    return arr[np.ix_(ys, xs)]


def patch_gt(gt: np.ndarray, grid_hw: tuple[int, int]) -> np.ndarray:
    """Pixel GT ``(H, W)`` -> per-patch GT ``(Np,)``, row-major over the grid.

    Nearest-resizes the label raster down to the ``(gh, gw)`` patch grid and
    flattens it, so the result lines up one-to-one with the ``(gh*gw, C)`` token
    layout from :func:`eodino.backbone.patch_features`.
    """
    return resize_nearest(gt, grid_hw).reshape(-1)


def patch_pixel_samples(
    tokens, gt: np.ndarray, grid_hw: tuple[int, int],
    fg: np.ndarray, class_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Per labeled-PIXEL ``(embedding, class)`` samples for the linear probe.

    Each labeled pixel takes the embedding of the patch it falls in (the dense
    linear-probe convention). Working at pixel — not patch — granularity gives
    enough samples per class for stratified CV (the benchmark GT has classes only
    tens of pixels large, i.e. ~1 patch at 14 px/patch) and makes the probe OA
    directly comparable to the unsupervised OA, which is also scored per pixel.

    Returns ``X (M, C)`` float32 and ``y (M,)`` int64 over pixels that are
    foreground (via their patch), ``gt > 0``, and ``gt in class_ids``. ``tokens``
    is the ``(Np, C)`` patch embedding tensor; ``fg`` the ``(Np,)`` patch mask.
    """
    tok = tokens.detach().cpu().float().numpy()
    gh, gw = grid_hw
    Hg, Wg = gt.shape
    rr = np.arange(Hg) * gh // Hg                       # pixel row -> patch row
    cc = np.arange(Wg) * gw // Wg                       # pixel col -> patch col
    pidx = rr[:, None] * gw + cc[None, :]               # (Hg, Wg) patch index/pixel
    pix_fg = fg.reshape(gh, gw)[rr[:, None], cc[None, :]]
    keep = pix_fg & (gt > 0) & np.isin(gt, class_ids)
    if not keep.any():
        return np.empty((0, tok.shape[1]), np.float32), np.empty((0,), np.int64)
    return tok[pidx[keep]].astype(np.float32), gt[keep].astype(np.int64)


# --------------------------------------------------------------------------- #
# Accumulator
# --------------------------------------------------------------------------- #
class MetricsAccumulator:
    def __init__(self, class_ids: list[int]):
        self.class_ids = sorted(class_ids)
        self._idx = {c: i for i, c in enumerate(self.class_ids)}
        n = len(self.class_ids)
        self.confusion = np.zeros((n, n), dtype=np.int64)
        self.n_tiles = 0
        self._sse = self._sse_aligned = 0.0
        self._n_mse = 0

    @property
    def k(self) -> int:
        return len(self.class_ids)

    def add_classification(self, pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> None:
        """``pred`` cluster map (-1 = none), ``gt`` labels, ``valid`` extra pixel mask.

        All three are ``(H, W)``. Only pixels with ``gt > 0``, a cluster, and
        ``valid`` are scored. GT values outside ``class_ids`` are ignored.
        """
        keep = valid & (pred >= 0) & (gt > 0) & np.isin(gt, self.class_ids)
        if not keep.any():
            return
        lut = np.full(int(gt.max()) + 1, -1, dtype=np.int64)
        for c, i in self._idx.items():
            if c < lut.size:
                lut[c] = i
        g, p = lut[gt[keep]], pred[keep]
        cont = np.bincount(g * self.k + p, minlength=self.k * self.k).reshape(self.k, self.k)
        from scipy.optimize import linear_sum_assignment  # lazy
        rows, cols = linear_sum_assignment(-cont)       # cluster `cols[i]` -> class `rows[i]`
        for r, c in zip(rows, cols):
            self.confusion[:, r] += cont[:, c]
        # clusters left unmatched (k > n_classes) are wrong by definition: no class column
        self.n_tiles += 1

    def add_reconstruction(self, recon: np.ndarray, image: np.ndarray, valid: np.ndarray) -> None:
        """``recon``/``image``: ``(H,W,3)`` uint8; ``valid``: ``(H,W)`` bool."""
        if not valid.any():
            return
        r = recon[valid].astype(np.float64) / 255.0
        t = image[valid].astype(np.float64) / 255.0
        self._sse += float(((r - t) ** 2).sum())
        A = np.concatenate([r, np.ones((len(r), 1))], axis=1)
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
        self._sse_aligned += float(((A @ coef - t) ** 2).sum())
        self._n_mse += t.size

    def summary(self) -> dict:
        c = self.confusion
        support = c.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cls_acc = np.where(support > 0, np.diag(c) / support, np.nan)
        total = c.sum()
        return {
            "overall_accuracy": float(np.trace(c) / total) if total else float("nan"),
            "average_accuracy": float(np.nanmean(cls_acc)) if total else float("nan"),
            "class_ids": self.class_ids,
            "class_accuracy": [None if np.isnan(a) else float(a) for a in cls_acc],
            "class_support": support.tolist(),
            "confusion_matrix": c.tolist(),
            "mse": self._sse / self._n_mse if self._n_mse else float("nan"),
            "mse_aligned": self._sse_aligned / self._n_mse if self._n_mse else float("nan"),
            "n_tiles": self.n_tiles,
            "n_labeled_pixels": int(total),
        }


# --------------------------------------------------------------------------- #
# Supervised linear probe (pooled-patch k-fold cross-validation)
# --------------------------------------------------------------------------- #
def kfold_linear_probe(
    tiles: list[tuple[np.ndarray, np.ndarray]],
    class_ids: list[int],
    n_folds: int = 10,
    seed: int = 0,
) -> dict:
    """Pooled k-fold CV of a LogisticRegression probe on labeled-pixel samples.

    ``tiles`` is one ``(X, y)`` pair per labeled tile from
    :func:`patch_pixel_samples`: ``X`` the per-labeled-pixel embeddings ``(M, C)``
    float, ``y`` their GT class ids ``(M,)`` int. All tiles' samples are POOLED,
    then ``StratifiedKFold`` folds over pixels so every fold sees every class (the
    benchmark tiles are spatially contiguous crops with largely disjoint class sets,
    so holding out whole tiles tests classes the probe never trained on and scores
    ~0 — pooling fixes that). This trades a mild within-tile spatial leakage for a
    usable score; it is still a far more honest estimate than the unsupervised
    Hungarian OA, which sees the GT before labeling.

    Returns a summary dict shaped like :meth:`MetricsAccumulator.summary` (so
    :func:`save_cv_report` can reuse the figure layout), plus CV fields:
    ``oa_std``/``aa_std`` and ``per_fold``. The probe emits real class ids, so the
    confusion matrix rows/cols are classes directly (no cluster matching).
    """
    from sklearn.linear_model import LogisticRegression   # lazy
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    class_ids = sorted(class_ids)
    k = len(class_ids)
    idx_of = {c: i for i, c in enumerate(class_ids)}
    n_tiles = len(tiles)

    X = np.concatenate([t[0] for t in tiles])            # (N, C) pooled pixel samples
    y = np.concatenate([t[1] for t in tiles])            # (N,)
    # Stratified folds need >= n_folds samples of each present class; clamp folds to
    # the smallest class count so every fold can hold out one of each.
    present = np.array([c for c in class_ids if (y == c).any()])
    min_count = int(min((y == c).sum() for c in present)) if present.size else 0
    if present.size < 2 or min_count < 2:
        raise ValueError(f"need >= 2 classes with >= 2 labeled patches each; "
                         f"got {present.size} classes, rarest has {min_count}")
    n_folds = max(2, min(n_folds, min_count))

    confusion = np.zeros((k, k), dtype=np.int64)
    per_fold, oas, aas = [], [], []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_idx, te_idx in skf.split(X, y):
        scaler = StandardScaler().fit(X[tr_idx])
        clf = LogisticRegression(max_iter=1000)
        clf.fit(scaler.transform(X[tr_idx]), y[tr_idx])
        pred = clf.predict(scaler.transform(X[te_idx]))

        g = np.array([idx_of[int(c)] for c in y[te_idx]])
        p = np.array([idx_of[int(c)] for c in pred])
        cm = np.bincount(g * k + p, minlength=k * k).reshape(k, k)
        confusion += cm

        support = cm.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cls_acc = np.where(support > 0, np.diag(cm) / support, np.nan)
        total = cm.sum()
        oa = float(np.trace(cm) / total) if total else float("nan")
        aa = float(np.nanmean(cls_acc)) if total else float("nan")
        oas.append(oa)
        aas.append(aa)
        per_fold.append({"oa": oa, "aa": aa, "n_test_px": int(total)})

    support = confusion.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cls_acc = np.where(support > 0, np.diag(confusion) / support, np.nan)
    return {
        "overall_accuracy": float(np.mean(oas)),
        "average_accuracy": float(np.nanmean(aas)),
        "oa_std": float(np.std(oas)),
        "aa_std": float(np.nanstd(aas)),
        "per_fold": per_fold,
        "class_ids": class_ids,
        "class_accuracy": [None if np.isnan(a) else float(a) for a in cls_acc],
        "class_support": support.tolist(),
        "confusion_matrix": confusion.tolist(),
        "n_folds": n_folds,
        "n_tiles": n_tiles,
        "n_labeled_pixels": int(confusion.sum()),
        "classifier": "logreg",
    }


# --------------------------------------------------------------------------- #
# Report (standalone image + json)
# --------------------------------------------------------------------------- #
# Reference palette (dataviz skill): light surface, ink tokens, blue sequential ramp.
_SURFACE, _INK, _INK2, _GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
_BLUE = "#2a78d6"
_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def save_report(summary: dict, out_dir: str | Path, title: str = "") -> Path:
    """Write ``metrics.png`` (standalone figure) and ``metrics.json`` into ``out_dir``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    ids = summary["class_ids"]
    n = len(ids)
    conf = np.array(summary["confusion_matrix"], dtype=float)
    rowsum = conf.sum(axis=1, keepdims=True)
    norm = np.divide(conf, rowsum, out=np.zeros_like(conf), where=rowsum > 0)
    acc = np.array([np.nan if a is None else a for a in summary["class_accuracy"]])
    labels = [str(i) for i in ids]

    fig = plt.figure(figsize=(13, 6.6), facecolor=_SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1], width_ratios=[1.15, 1],
                          left=0.06, right=0.97, top=0.93, bottom=0.10, hspace=0.30, wspace=0.28)
    fig.suptitle(title or "Segmentation metrics", x=0.06, y=0.985, ha="left",
                 fontsize=13, color=_INK, fontweight="bold")

    # headline figures -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    kpis = [
        ("Overall accuracy", f"{summary['overall_accuracy']:.1%}"),
        ("Average class accuracy", f"{summary['average_accuracy']:.1%}"),
        ("Feature-recon MSE", f"{summary['mse']:.4f}"),
        ("MSE (affine-aligned)", f"{summary['mse_aligned']:.4f}"),
        ("Scored", f"{summary['n_labeled_pixels']:,} px / {summary['n_tiles']} tiles"),
    ]
    for j, (name, val) in enumerate(kpis):
        x = j / len(kpis)
        ax.text(x, 0.95, val, transform=ax.transAxes, fontsize=16, color=_INK,
                fontweight="bold", va="top")
        ax.text(x, 0.20, name, transform=ax.transAxes, fontsize=9.5, color=_INK2, va="top")

    # confusion matrix (row-normalized colour; counts in the JSON) -------------
    ax = fig.add_subplot(gs[1, 0], facecolor=_SURFACE)
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted class (Hungarian-matched cluster)", color=_INK2, fontsize=9.5)
    ax.set_ylabel("True class", color=_INK2, fontsize=9.5)
    ax.set_title("Confusion matrix (share of each true class)", loc="left",
                 color=_INK, fontsize=11)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 12:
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
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.axvline(summary["overall_accuracy"], color=_INK2, lw=1, ls=(0, (4, 3)))
    ax.text(summary["overall_accuracy"], -0.75, "overall", color=_INK2, fontsize=8,
            ha="center", va="bottom")
    ax.set_title("Class accuracy (recall)", loc="left", color=_INK, fontsize=11)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    ax.grid(axis="x", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    for yi, a in zip(y, acc):
        ax.text((0 if np.isnan(a) else a) + 0.015, yi, "no samples" if np.isnan(a) else f"{a:.0%}",
                va="center", fontsize=8.5, color=_INK2)

    path = out / "metrics.png"
    fig.savefig(path, dpi=160, facecolor=_SURFACE)
    plt.close(fig)
    return path


def save_cv_report(summary: dict, out_dir: str | Path, title: str = "") -> Path:
    """Write ``cv_metrics.json`` + ``cv_metrics.png`` for the k-fold probe summary.

    Reuses the :func:`save_report` palette and the confusion-matrix / per-class-bar
    layout, with the KPI row carrying mean±std OA/AA and a per-fold OA strip in
    place of the reconstruction-MSE figures (the probe has no reconstruction).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv_metrics.json").write_text(json.dumps(summary, indent=2))

    ids = summary["class_ids"]
    n = len(ids)
    conf = np.array(summary["confusion_matrix"], dtype=float)
    rowsum = conf.sum(axis=1, keepdims=True)
    norm = np.divide(conf, rowsum, out=np.zeros_like(conf), where=rowsum > 0)
    acc = np.array([np.nan if a is None else a for a in summary["class_accuracy"]])
    labels = [str(i) for i in ids]

    fig = plt.figure(figsize=(13, 6.6), facecolor=_SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1], width_ratios=[1.15, 1],
                          left=0.06, right=0.97, top=0.93, bottom=0.10, hspace=0.30, wspace=0.28)
    fig.suptitle(title or "Linear-probe k-fold CV", x=0.06, y=0.985, ha="left",
                 fontsize=13, color=_INK, fontweight="bold")

    # headline figures -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    folds = summary["per_fold"]
    kpis = [
        ("Overall accuracy", f"{summary['overall_accuracy']:.1%} ± {summary['oa_std']:.1%}"),
        ("Average class accuracy", f"{summary['average_accuracy']:.1%} ± {summary['aa_std']:.1%}"),
        ("Folds", f"{summary['n_folds']} (per-tile, held out)"),
        ("Classifier", summary.get("classifier", "logreg")),
        ("Scored", f"{summary['n_labeled_pixels']:,} px / {summary['n_tiles']} tiles"),
    ]
    for j, (name, val) in enumerate(kpis):
        x = j / len(kpis)
        ax.text(x, 0.95, val, transform=ax.transAxes, fontsize=15, color=_INK,
                fontweight="bold", va="top")
        ax.text(x, 0.20, name, transform=ax.transAxes, fontsize=9.5, color=_INK2, va="top")

    # confusion matrix (row-normalized colour; counts in the JSON) -------------
    ax = fig.add_subplot(gs[1, 0], facecolor=_SURFACE)
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted class (probe)", color=_INK2, fontsize=9.5)
    ax.set_ylabel("True class", color=_INK2, fontsize=9.5)
    ax.set_title("Confusion matrix (share of each true class)", loc="left",
                 color=_INK, fontsize=11)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 12:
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
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.axvline(summary["overall_accuracy"], color=_INK2, lw=1, ls=(0, (4, 3)))
    ax.text(summary["overall_accuracy"], -0.75, "overall", color=_INK2, fontsize=8,
            ha="center", va="bottom")
    ax.set_title("Class accuracy (recall, pooled over folds)", loc="left", color=_INK, fontsize=11)
    ax.tick_params(colors=_INK2, length=0, labelsize=8.5)
    ax.grid(axis="x", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    for yi, a in zip(y, acc):
        ax.text((0 if np.isnan(a) else a) + 0.015, yi, "no samples" if np.isnan(a) else f"{a:.0%}",
                va="center", fontsize=8.5, color=_INK2)

    path = out / "cv_metrics.png"
    fig.savefig(path, dpi=160, facecolor=_SURFACE)
    plt.close(fig)
    return path
