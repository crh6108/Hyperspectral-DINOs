"""
metrics — score how well DINOv2 patch embeddings separate the ground-truth classes.

Setup (all decided in :mod:`eodino.tiling` and ``scripts/infer.py``):
  * a scene is cropped to a whole number of patches; each patch is one TILE with one
    embedding vector and (when enough of it is labeled) one class label;
  * the tiles are randomly split into TRAIN and TEST (or into k cross-validation folds);
  * a small "head" is fitted on the train tiles and asked to label the test tiles.

Three heads are available (``--head``); the DINOv2 backbone itself is never changed:
  - ``mlp``    : a small neural network (scikit-learn ``MLPClassifier``).  [default]
  - ``logreg`` : logistic regression, a single linear layer (``LogisticRegression``).
  - ``road``   : a fixed tiny MLP with one hidden layer of 2 units (``MLPClassifier``) on the tile
                 embeddings. NOTE: ``scripts/infer.py --head road`` no longer uses this one; it
                 runs the pixel-level upsampling decoder in :mod:`eodino.road_decoder` (whose
                 per-pixel head is the same 2-unit MLP). This tile version is kept so
                 :func:`evaluate_folds` still accepts every name in ``HEADS``.
  - ``kmeans`` : unsupervised KMeans clusters, each named after the class it overlaps most
                 in the TRAIN tiles (Hungarian matching) -- see :class:`KMeansHead`.

Reported (see :func:`evaluate_folds`):
  - overall accuracy (OA)  : share of test tiles labeled correctly,
  - average accuracy (AA)  : mean of the per-class recalls (rare classes count equally),
  - precision / recall / F1: macro-averaged (every class counts equally), mean and std over
                             the folds, plus the same three per class (``class_precision`` ...).
                             Macro recall equals AA; micro P / R / F1 would all equal OA,
                             so only the macro versions are stored (see :func:`_prf`),
  - class accuracy         : per-class recall, pooled over all folds,
  - confusion matrix       : rows = true class, cols = predicted class, summed over folds,
  - feature-reconstruction MSE (:class:`MseAccumulator`): the 3-component feature PCA (as
    RGB, upsampled) compared with the input tile, on foreground pixels, in [0,1] units.

Caveat on the MSE: feature-PCA components have arbitrary sign and order, so they are not
aligned with the input PCA channels. ``mse`` is the literal comparison; ``mse_aligned``
first fits the best affine map recon -> input (least squares), which removes that
arbitrariness and is the more interpretable number.

Honesty note: the encoder sees the whole scene (so test tiles' pixels are visible to it as
context, with no labels), and neighbouring tiles look alike, so scores are somewhat
optimistic. That is the usual dense-probe protocol; compare runs against each other.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

LABEL_EXTS = (".mat", ".npy", ".npz", ".tif", ".tiff", ".png")
HEADS = ("mlp", "logreg", "kmeans", "road")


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
# Heads: what gets trained on the train tiles
# --------------------------------------------------------------------------- #
class KMeansHead:
    """KMeans used as a classifier, so it can be scored on held-out tiles like the others.

    ``fit``     : cluster the TRAIN embeddings into ``n_clusters`` groups, then name each
                  cluster after a class using only the TRAIN labels (Hungarian matching:
                  the one-to-one pairing of clusters and classes with the most overlap).
                  A cluster left without a partner takes the class it overlaps most.
    ``predict`` : assign each test embedding to its nearest cluster, then output that
                  cluster's class. The test labels are never used to name clusters, so
                  unlike matching on the test data this is a fair score.
    """

    def __init__(self, n_clusters: int, seed: int = 0):
        self.n_clusters = n_clusters
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KMeansHead":
        from scipy.optimize import linear_sum_assignment  # lazy
        from sklearn.cluster import KMeans                # lazy

        classes = np.unique(y)                                       # classes seen in train
        k = min(self.n_clusters, len(X))
        self.km_ = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(X)
        cls_idx = np.searchsorted(classes, y)                        # class -> 0..n_classes-1
        overlap = np.zeros((k, len(classes)), dtype=np.int64)        # overlap[c, j] = train
        np.add.at(overlap, (self.km_.labels_, cls_idx), 1)           # patches in cluster c with class j
        # Default: each cluster takes its most-overlapping class (the most common class
        # overall if the cluster is empty) ...
        most_common = np.bincount(cls_idx).argmax()
        best = np.where(overlap.sum(axis=1) > 0, overlap.argmax(axis=1), most_common)
        # ... then the Hungarian pairing overrides it with the best one-to-one assignment.
        rows, cols = linear_sum_assignment(-overlap)
        best[rows] = cols
        self.cluster_to_class_ = classes[best]                       # back to real class ids
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.cluster_to_class_[self.km_.predict(X)]


def build_head(name: str, n_classes: int, hidden: tuple[int, ...] = (512, 128), seed: int = 0):
    """A fresh, untrained head plus whether its inputs should be standardized first.

    Returns ``(estimator, scale_inputs)``. A new object is built for every fold so no fold
    can reuse what another fold learned. The MLP and logistic regression need scaled
    inputs; KMeans is run on the raw embeddings, as the project's KMeans baseline always was.
    """
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier        # lazy
        # hidden layers + scikit-learn's softmax output layer over the classes
        return MLPClassifier(hidden_layer_sizes=tuple(hidden), max_iter=1000, random_state=seed), True
    if name == "road":
        from sklearn.neural_network import MLPClassifier        # lazy
        # fixed tiny MLP: one hidden layer of 2 units; ignores ``hidden`` / --mlp-hidden
        return MLPClassifier(hidden_layer_sizes=(2,), max_iter=1000, random_state=seed), True
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression     # lazy
        return LogisticRegression(max_iter=1000), True
    if name == "kmeans":
        return KMeansHead(n_clusters=n_classes, seed=seed), False
    raise ValueError(f"unknown head {name!r}; choose from {HEADS}")


# --------------------------------------------------------------------------- #
# Train / test scoring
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

def evaluate_folds(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    class_ids: list[int],
    head: str = "mlp",
    hidden: tuple[int, ...] = (512, 128),
    seed: int = 0,
    pred_out: Optional[np.ndarray] = None,
) -> dict:
    """Train the head on each fold's train tiles and score it on that fold's test tiles.

    ``pred_out`` (optional, ``(N,)`` int array pre-filled with -1) receives each scored test
    tile's predicted class id, in place. With CV every tile is tested once, so it ends up
    holding one prediction per labeled tile; with a single split only the test tiles are set.

    ``X`` is ``(N, C)``: one embedding per tile of the scene (ALL tiles, in row-major grid
    order). ``y`` is ``(N,)``: that tile's class id, or ``-1`` when unlabeled. ``folds`` is
    a list of ``(train_idx, test_idx)`` index arrays over the N tiles (from
    :func:`eodino.tiling.make_folds`). Only labeled tiles are used to train or to score.

    For every fold: standardize on the train tiles (when the head needs it), fit a fresh
    head, predict the test tiles, count a confusion matrix, and record that fold's OA / AA
    plus how many tiles landed on each side. A fold whose train side has fewer than two
    classes cannot be fitted and is recorded as skipped.

    Returns a JSON-friendly summary: OA / AA as the mean over scored folds (``*_std`` is
    ``None`` with a single fold), per-class recall and the confusion matrix pooled over
    folds, and one ``per_fold`` record per fold.
    """
    from sklearn.preprocessing import StandardScaler   # lazy

    class_ids = sorted(int(c) for c in class_ids)
    k = len(class_ids)
    # class id -> row/column number in the confusion matrix (ids like 3, 7, 12 -> 0, 1, 2)
    lut = np.full(max(class_ids) + 1, -1, dtype=np.int64)
    lut[class_ids] = np.arange(k)

    labeled = y >= 0
    if labeled.sum() < 2 or np.unique(y[labeled]).size < 2:
        raise ValueError(f"need >= 2 classes among labeled tiles; got "
                         f"{np.unique(y[labeled]).size} classes in {int(labeled.sum())} tiles")

    confusion = np.zeros((k, k), dtype=np.int64)       # pooled over folds
    per_fold, oas, aas = [], [], []
    fold_prf = []                                      # per scored fold: (precision, recall, f1) per class
    for n, (tr_all, te_all) in enumerate(folds, start=1):
        tr = tr_all[labeled[tr_all]]                   # labeled tiles on each side
        te = te_all[labeled[te_all]]
        rec = {
            "fold": n,
            "train_tiles": int(len(tr_all)), "test_tiles": int(len(te_all)),
            "labeled_train": int(len(tr)), "labeled_test": int(len(te)),
            "missing_in_train": [c for c in class_ids if not (y[tr] == c).any()],
            "missing_in_test": [c for c in class_ids if not (y[te] == c).any()],
            "oa": None, "aa": None, "precision": None, "recall": None, "f1": None,
            "skipped": None,
        }
        if np.unique(y[tr]).size < 2:
            rec["skipped"] = "fewer than 2 classes among labeled train tiles"
        elif len(te) == 0:
            rec["skipped"] = "no labeled test tiles"
        if rec["skipped"]:
            per_fold.append(rec)
            continue

        clf, scale = build_head(head, k, hidden, seed)
        Xtr, Xte = X[tr], X[te]
        if scale:                                      # fit the scaler on TRAIN only
            scaler = StandardScaler().fit(Xtr)
            Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        if pred_out is not None:
            pred_out[te] = pred

        # Count (true, predicted) pairs: pair (g, p) becomes the single number g*k + p,
        # np.bincount counts each number, and reshape turns the counts into a k x k table.
        g, p = lut[y[te]], lut[pred]
        cm = np.bincount(g * k + p, minlength=k * k).reshape(k, k)
        confusion += cm
        fold_prf.append(score_fold(rec, cm))
        oas.append(rec["oa"])
        aas.append(rec["aa"])
        per_fold.append(rec)

    return summarize_folds(head, class_ids, confusion, per_fold, fold_prf, oas, aas, len(folds))


def score_fold(rec: dict, cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill one fold record's OA / AA / macro precision, recall, F1 from its confusion matrix.

    Returns the per-class ``(precision, recall, f1)`` arrays, which :func:`summarize_folds`
    needs for the per-class mean / std. Shared by :func:`evaluate_folds` (tile heads) and
    :mod:`eodino.road_decoder` (pixel-level road decoder), so both write the same JSON.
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


def save_report(summary: dict, out_dir: str | Path, title: str = "") -> Path:
    """Write ``metrics.json`` (the full summary) and ``metrics.png`` (one-page figure)."""
    import matplotlib
    matplotlib.use("Agg")                       # draw to files; no window needed
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    ids = summary["class_ids"]
    n = len(ids)
    conf = np.array(summary["confusion_matrix"], dtype=float)
    rowsum = conf.sum(axis=1, keepdims=True)
    norm = np.divide(conf, rowsum, out=np.zeros_like(conf), where=rowsum > 0)   # rows sum to 1
    acc = np.array([np.nan if a is None else a for a in summary["class_accuracy"]])
    labels = [str(i) for i in ids]
    folds = summary["n_folds"]
    split = "1 split" if folds == 1 else f"{folds}-fold CV"

    fig = plt.figure(figsize=(13, 6.6), facecolor=_SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1], width_ratios=[1.15, 1],
                          left=0.06, right=0.97, top=0.93, bottom=0.10, hspace=0.30, wspace=0.28)
    fig.suptitle(title or "Patch-classification metrics", x=0.06, y=0.985, ha="left",
                 fontsize=13, color=_INK, fontweight="bold")

    # headline figures -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    kpis = [
        ("Overall accuracy", _pm(summary["overall_accuracy"], summary.get("oa_std"))),
        ("Average class accuracy", _pm(summary["average_accuracy"], summary.get("aa_std"))),
        ("Head / evaluation", f"{summary['classifier']} / {split}"),
        ("Test tiles scored", f"{summary['n_scored_tiles']:,}"),
        ("Feature-recon MSE (aligned)", f"{summary['mse_aligned']:.4f}"),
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
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.axvline(summary["overall_accuracy"], color=_INK2, lw=1, ls=(0, (4, 3)))
    ax.text(summary["overall_accuracy"], -0.75, "overall", color=_INK2, fontsize=8,
            ha="center", va="bottom")
    ax.set_title("Class accuracy (recall" + (", pooled over folds)" if folds > 1 else ")"),
                 loc="left", color=_INK, fontsize=11)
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


def save_loss_plot(per_fold: list[dict], out_path: str | Path, title: str = "",
                   ylabel: str = "Training loss (weighted BCE)") -> Optional[Path]:
    """Draw every cross-validation fold's training-loss curve on ONE set of axes; return the PNG path.

    ``per_fold`` is the ``per_fold`` list of a metrics summary; a record contributes a curve when it
    has a non-empty ``loss_curve`` (a skipped fold has ``None``). Returns ``None`` when no fold has
    one (e.g. the tile heads, which do not record a loss), writing nothing.

    Per fold: the raw per-step loss (thin, faint: each step is only a few random windows, so it is
    noisy) under a trailing-mean line (the trend to read). Folds take categorical colours in order;
    past 8 folds all curves share one neutral grey instead of cycling hues. A legend is always shown
    and, up to 4 folds, each curve is also labelled at its right-hand end.
    """
    curves = [(r.get("fold", i + 1), np.asarray(r["loss_curve"], dtype=np.float64))
              for i, r in enumerate(per_fold) if r.get("loss_curve")]
    if not curves:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    steps = max(len(v) for _, v in curves)
    win = max(1, steps // 15)                                  # ~7% of the run
    many = len(curves) > len(_CAT)
    colors = ["#8a8985"] * len(curves) if many else _CAT[:len(curves)]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=_SURFACE)
    fig.subplots_adjust(left=0.085, right=0.88 if len(curves) <= 4 else 0.97, top=0.84, bottom=0.14)
    ax.set_facecolor(_SURFACE)
    smooth_end = []
    for (fold, v), c in zip(curves, colors):
        x = np.arange(1, len(v) + 1)
        ax.plot(x, v, color=c, lw=0.8, alpha=0.28, solid_capstyle="round")        # raw, every step
        s = _trailing_mean(v, win)
        ax.plot(x, s, color=c, lw=2.0, solid_capstyle="round", label=f"Fold {fold}")
        smooth_end.append(float(s[-1]))
    ax.set_ylim(0, float(max(v.max() for _, v in curves)) * 1.05)          # the true max: never clip a step
    ax.set_xlim(1, max(steps, 2))                              # a 1-step curve would give identical limits
    if len(curves) <= 4:                                       # direct labels at the line ends
        ys = _spread_labels(smooth_end, 0.055 * ax.get_ylim()[1])
        for (fold, v), c, y0, y1 in zip(curves, colors, smooth_end, ys):
            ax.annotate(f"Fold {fold}", xy=(len(v), y0), xytext=(steps * 1.015, y1), color=_INK,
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
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=1 if len(curves) <= 4 else 2,
                    handlelength=1.6, labelcolor=_INK)
    for h in leg.legend_handles:
        h.set_linewidth(2.0)
    fig.text(0.085, 0.955, title or "Decoder training loss", ha="left", va="top", fontsize=13,
             color=_INK, fontweight="bold")
    fig.text(0.085, 0.905, f"One curve per cross-validation fold ({len(curves)}). "
             f"Bold = trailing mean over {win} steps, faint = every step.",
             ha="left", va="top", fontsize=9.5, color=_INK2)
    fig.savefig(out, dpi=160, facecolor=_SURFACE)
    plt.close(fig)
    return out
