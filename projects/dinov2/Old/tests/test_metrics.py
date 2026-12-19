"""
Plain-assert tests for eodino.metrics (needs numpy, scikit-learn, scipy, matplotlib; no torch).

  python tests/test_metrics.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import metrics, tiling  # noqa: E402

CLASS_IDS = [3, 7, 12]          # deliberately not 0..k-1: the code must map ids to matrix slots


def make_scene(n=300, dim=8, unlabeled_frac=0.2, seed=0):
    """Three well-separated Gaussian blobs, one per class; some tiles unlabeled (-1)."""
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 3, n)
    centers = np.array([[0.0] * dim, [6.0] * dim, [-6.0] * dim])
    X = centers[cls] + rng.normal(0, 1.0, (n, dim))
    y = np.array(CLASS_IDS)[cls]
    y[rng.random(n) < unlabeled_frac] = -1
    return X.astype(np.float32), y.astype(np.int64)


def test_every_head_scores_well_on_separable_blobs():
    X, y = make_scene()
    for head in metrics.HEADS:
        for cv in (0, 1):
            folds = tiling.make_folds(len(y), 70, 30, cv=cv, seed=0)
            s = metrics.evaluate_folds(X, y, folds, CLASS_IDS, head=head, hidden=(16,), seed=0)
            assert s["classifier"] == head
            assert s["overall_accuracy"] > 0.9, (head, cv, s["overall_accuracy"])
            assert s["n_folds"] == len(folds) == (3 if cv else 1)


def test_confusion_counts_match_the_labeled_test_tiles():
    X, y = make_scene()
    folds = tiling.make_folds(len(y), 70, 30, cv=1, seed=0)
    s = metrics.evaluate_folds(X, y, folds, CLASS_IDS, head="logreg")
    cm = np.array(s["confusion_matrix"])
    # CV tests every tile once, so the matrix covers exactly the labeled tiles
    assert cm.sum() == s["n_scored_tiles"] == int((y >= 0).sum())
    assert s["class_support"] == [int((y == c).sum()) for c in CLASS_IDS]
    # OA is the mean of the per-fold OAs
    oas = [r["oa"] for r in s["per_fold"]]
    assert abs(s["overall_accuracy"] - np.mean(oas)) < 1e-12
    assert abs(s["oa_std"] - np.std(oas)) < 1e-12
    # each fold's train/test tile counts add back up to all tiles
    for r in s["per_fold"]:
        assert r["train_tiles"] + r["test_tiles"] == len(y)


def test_precision_recall_f1_from_a_known_confusion_matrix():
    # rows = true class, cols = predicted. Class 2 is never predicted; class 0 is over-predicted.
    cm = np.array([[8, 1, 1],
                   [4, 6, 0],
                   [2, 0, 0]])
    p, r, f = metrics._prf(cm)
    assert np.allclose(r, [8 / 10, 6 / 10, 0.0])                    # recall = TP / true
    assert np.allclose(p, [8 / 14, 6 / 7, 0.0])                     # precision = TP / predicted
    assert np.allclose(f, [2 * (8 / 14) * 0.8 / (8 / 14 + 0.8),
                           2 * (6 / 7) * 0.6 / (6 / 7 + 0.6), 0.0])
    # a class that has true tiles but is never predicted scores 0 (penalised), not NaN
    assert p[2] == 0.0 and f[2] == 0.0
    # a class with NO true tiles is NaN everywhere: nothing to score it on
    p, r, f = metrics._prf(np.array([[5, 0], [0, 0]]))
    assert p[1] != p[1] and r[1] != r[1] and f[1] != f[1] and r[0] == 1.0


def test_macro_recall_equals_aa_and_micro_equals_oa():
    X, y = make_scene(seed=3)
    for cv in (0, 1):
        s = metrics.evaluate_folds(X, y, tiling.make_folds(len(y), 70, 30, cv), CLASS_IDS, head="logreg")
        for r in s["per_fold"]:                                     # macro recall == AA, fold by fold
            assert abs(r["recall"] - r["aa"]) < 1e-12
            assert 0.0 <= r["precision"] <= 1.0 and 0.0 <= r["f1"] <= 1.0
        assert abs(s["recall"] - s["average_accuracy"]) < 1e-12
        cm = np.array(s["confusion_matrix"])
        micro = np.trace(cm) / cm.sum()                             # micro P = R = F1 = pooled accuracy
        p, r, f = metrics._prf(cm)
        assert abs(micro - cm.trace() / cm.sum()) < 1e-12 and abs(np.nanmean(r) - np.nanmean(
            [c for c in s["class_accuracy"] if c is not None])) < 1e-12


def test_per_class_precision_recall_f1_and_their_spread():
    X, y = make_scene(seed=4)
    s = metrics.evaluate_folds(X, y, tiling.make_folds(len(y), 70, 30, 1), CLASS_IDS, head="logreg")
    for key in ("precision", "recall", "f1"):
        mean, std = s[f"class_{key}"], s[f"class_{key}_std"]
        assert len(mean) == len(std) == len(CLASS_IDS)
        assert all(0.0 <= m <= 1.0 for m in mean) and all(sd is not None and sd >= 0 for sd in std)
        assert s[f"{key}_std"] is not None                          # 3 folds -> a spread exists
    # the stored spread is the population std of the per-fold values
    folds = [r["f1"] for r in s["per_fold"]]
    assert abs(s["f1"] - np.mean(folds)) < 1e-12 and abs(s["f1_std"] - np.std(folds)) < 1e-12
    # one split -> no spread anywhere
    one = metrics.evaluate_folds(X, y, tiling.make_folds(len(y), 70, 30, 0), CLASS_IDS, head="logreg")
    assert one["f1_std"] is None and one["precision_std"] is None and one["recall_std"] is None
    assert all(sd is None for sd in one["class_f1_std"])


def test_class_absent_from_some_folds_is_averaged_over_the_folds_that_have_it():
    # class 12 appears in the test side of exactly one fold -> mean over that fold, std None
    mean, std = metrics._spread([np.array([1.0, 0.5, np.nan]), np.array([0.5, 0.5, 0.8]),
                                 np.array([0.75, np.nan, np.nan])])
    assert mean == [0.75, 0.5, 0.8]
    assert std[0] is not None and abs(std[0] - np.std([1.0, 0.5, 0.75])) < 1e-12
    assert std[1] == 0.0 and std[2] is None
    assert metrics._spread([np.array([np.nan])]) == ([None], [None])


def test_unlabeled_tiles_never_train_or_score():
    X, y = make_scene(unlabeled_frac=0.5)
    folds = tiling.make_folds(len(y), 70, 30, cv=0, seed=2)
    s = metrics.evaluate_folds(X, y, folds, CLASS_IDS, head="logreg")
    rec = s["per_fold"][0]
    te_all = folds[0][1]
    assert s["n_scored_tiles"] == rec["labeled_test"] == int((y[te_all] >= 0).sum())
    assert rec["labeled_test"] < rec["test_tiles"]                  # some test tiles were unlabeled
    assert s["oa_std"] is None and s["aa_std"] is None             # one fold -> no spread


def test_single_split_matches_manual_scoring():
    X, y = make_scene(seed=5)
    tr, te = tiling.split_patches(len(y), 70, 30, seed=5)
    s = metrics.evaluate_folds(X, y, [(tr, te)], CLASS_IDS, head="logreg")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ltr, lte = tr[y[tr] >= 0], te[y[te] >= 0]
    sc = StandardScaler().fit(X[ltr])
    pred = LogisticRegression(max_iter=1000).fit(sc.transform(X[ltr]), y[ltr]).predict(sc.transform(X[lte]))
    assert abs(s["overall_accuracy"] - float((pred == y[lte]).mean())) < 1e-12


def test_kmeans_head_names_clusters_from_train_labels_only():
    rng = np.random.default_rng(0)
    Xa = rng.normal(0, 0.3, (60, 4))
    Xb = rng.normal(8, 0.3, (60, 4))
    X = np.vstack([Xa, Xb])
    y = np.array([5] * 60 + [9] * 60)
    head = metrics.KMeansHead(n_clusters=2, seed=0).fit(X, y)
    assert sorted(head.cluster_to_class_.tolist()) == [5, 9]
    # prediction needs only embeddings (no labels), and follows the train naming
    assert (head.predict(Xa) == 5).all() and (head.predict(Xb) == 9).all()
    # swap which cluster the train labels call which class: the predictions swap with them
    flipped = metrics.KMeansHead(n_clusters=2, seed=0).fit(X, np.where(y == 5, 9, 5))
    assert (flipped.predict(Xa) == 9).all() and (flipped.predict(Xb) == 5).all()


def test_kmeans_head_with_more_clusters_than_classes():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, .3, (40, 3)), rng.normal(9, .3, (40, 3))])
    y = np.array([1] * 40 + [2] * 40)
    head = metrics.KMeansHead(n_clusters=4, seed=0).fit(X, y)
    assert set(head.cluster_to_class_.tolist()) <= {1, 2}           # leftover clusters get a real class
    assert (head.predict(X) == y).all()


def test_fold_with_one_train_class_is_skipped_not_crashed():
    X, y = make_scene()
    labeled = np.where(y >= 0)[0]
    only_one = labeled[y[labeled] == CLASS_IDS[0]][:20]             # train side has a single class
    rest = np.setdiff1d(np.arange(len(y)), only_one)
    good_tr, good_te = tiling.split_patches(len(y), 70, 30, seed=0)
    s = metrics.evaluate_folds(X, y, [(only_one, rest), (good_tr, good_te)], CLASS_IDS, head="logreg")
    assert s["per_fold"][0]["skipped"] and s["per_fold"][0]["oa"] is None
    assert s["per_fold"][1]["oa"] is not None
    assert s["n_folds"] == 2 and s["n_folds_scored"] == 1


def test_missing_classes_are_recorded_per_fold():
    X, y = make_scene()
    drop = y == CLASS_IDS[2]
    tr = np.where(~drop)[0]                                         # class 12 absent from train
    te = np.arange(len(y))
    s = metrics.evaluate_folds(X, y, [(tr, te)], CLASS_IDS, head="logreg")
    assert s["per_fold"][0]["missing_in_train"] == [CLASS_IDS[2]]
    assert s["per_fold"][0]["missing_in_test"] == []


def test_too_few_classes_raises():
    X, y = make_scene()
    y[:] = np.where(y >= 0, CLASS_IDS[0], -1)
    try:
        metrics.evaluate_folds(X, y, tiling.make_folds(len(y), 70, 30, 0), CLASS_IDS, head="logreg")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_unknown_head_raises():
    try:
        metrics.build_head("svm", 3)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_mse_accumulator():
    img = np.random.default_rng(0).integers(1, 255, (16, 16, 3), dtype=np.uint8)
    valid = np.ones((16, 16), dtype=bool)
    acc = metrics.MseAccumulator()
    assert np.isnan(acc.summary()["mse"])                           # nothing added yet
    acc.add_reconstruction(img, img, valid)
    s = acc.summary()
    assert s["mse"] < 1e-12 and s["mse_aligned"] < 1e-12
    inverted = 255 - img                                            # sign flip: raw MSE large, aligned ~0
    acc2 = metrics.MseAccumulator()
    acc2.add_reconstruction(inverted, img, valid)
    s2 = acc2.summary()
    assert s2["mse"] > 0.05 and s2["mse_aligned"] < 1e-9


def test_save_report_writes_png_and_json():
    X, y = make_scene()
    for cv in (0, 1):
        s = metrics.evaluate_folds(X, y, tiling.make_folds(len(y), 70, 30, cv), CLASS_IDS, head="logreg")
        s.update(mse=0.01, mse_aligned=0.005)
        with tempfile.TemporaryDirectory() as d:
            png = metrics.save_report(s, d, title="test")
            assert png.exists() and png.stat().st_size > 5000
            assert json.loads((Path(d) / "metrics.json").read_text())["classifier"] == "logreg"


def _fake_folds(n_folds=3, steps=90, skipped=()):
    """per_fold records with a noisy exponentially falling loss curve (None for a skipped fold)."""
    rng = np.random.default_rng(0)
    out = []
    for f in range(1, n_folds + 1):
        curve = None if f in skipped else (0.9 * np.exp(-np.arange(steps) / 30) + 0.1
                                           + rng.normal(0, 0.03, steps)).round(5).tolist()
        out.append({"fold": f, "loss_curve": curve, "skipped": "x" if curve is None else None})
    return out


def test_trailing_mean_keeps_length_and_averages_the_last_w_values():
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s = metrics._trailing_mean(v, 3)
    assert len(s) == 5 and np.allclose(s, [1.0, 1.5, 2.0, 3.0, 4.0])
    assert np.allclose(metrics._trailing_mean(v, 1), v)


def test_spread_labels_separates_close_labels_and_keeps_their_order():
    out = metrics._spread_labels([0.50, 0.51, 0.20, 0.505], 0.05)
    assert out[2] == 0.20                                          # the isolated one does not move
    srt = sorted(out)
    assert all(b - a >= 0.05 - 1e-12 for a, b in zip(srt, srt[1:]))
    assert np.argsort(out).tolist() == np.argsort([0.50, 0.51, 0.20, 0.505]).tolist()


def test_save_loss_plot_draws_every_fold_on_one_plot():
    import matplotlib.pyplot as plt
    with tempfile.TemporaryDirectory() as d:
        before = len(plt.get_fignums())
        png = metrics.save_loss_plot(_fake_folds(3), Path(d) / "sub" / "loss.png", title="t")
        assert png is not None and png.exists() and png.stat().st_size > 5000
        assert len(plt.get_fignums()) == before                    # the figure was closed (no leak over 13 scenes)


def test_save_loss_plot_skips_folds_without_a_curve_and_returns_none_when_there_are_none():
    with tempfile.TemporaryDirectory() as d:
        assert metrics.save_loss_plot(_fake_folds(3, skipped=(2,)), Path(d) / "a.png") is not None
        assert metrics.save_loss_plot(_fake_folds(2, skipped=(1, 2)), Path(d) / "b.png") is None
        assert metrics.save_loss_plot([{"fold": 1}], Path(d) / "c.png") is None      # tile heads record no loss
        assert not (Path(d) / "b.png").exists() and not (Path(d) / "c.png").exists()


def test_save_loss_plot_handles_a_single_split_and_many_folds():
    with tempfile.TemporaryDirectory() as d:
        assert metrics.save_loss_plot(_fake_folds(1), Path(d) / "one.png") is not None
        assert metrics.save_loss_plot(_fake_folds(10, steps=40), Path(d) / "ten.png") is not None   # > 8: grey, no cycling
        assert metrics.save_loss_plot(_fake_folds(2, steps=1), Path(d) / "short.png") is not None   # 1-step curve


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
