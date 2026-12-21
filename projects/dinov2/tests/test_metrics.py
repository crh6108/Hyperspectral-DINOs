"""
Plain-assert tests for eodino.metrics: fold scoring and the two reports (needs numpy and matplotlib;
no torch, no sklearn). The sklearn heads and their fold loop moved to Old/ with their tests.

  python tests/test_metrics.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import metrics  # noqa: E402

ROAD = 7                         # deliberately not 1: ids must map to matrix slots


def fold_record(cm):
    """What road_decoder.loso_folds does for one scored fold: fill a record, return (record, prf)."""
    rec = {"fold": 1, "oa": None, "aa": None, "precision": None, "recall": None, "f1": None, "skipped": None}
    return rec, metrics.score_fold(rec, np.asarray(cm))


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
    # a class that has true pixels but is never predicted scores 0 (penalised), not NaN
    assert p[2] == 0.0 and f[2] == 0.0
    # a class with NO true pixels is NaN everywhere: nothing to score it on
    p, r, f = metrics._prf(np.array([[5, 0], [0, 0]]))
    assert p[1] != p[1] and r[1] != r[1] and f[1] != f[1] and r[0] == 1.0


def test_score_fold_fills_the_record_and_macro_recall_equals_aa():
    cm = np.array([[90, 10], [5, 45]])                              # not-road, road
    rec, (p, r, f) = fold_record(cm)
    assert abs(rec["oa"] - 135 / 150) < 1e-12
    assert abs(rec["aa"] - np.mean([0.9, 0.9])) < 1e-12
    assert abs(rec["recall"] - rec["aa"]) < 1e-12                   # macro recall == AA
    assert abs(rec["precision"] - np.mean([90 / 95, 45 / 55])) < 1e-12
    assert 0.0 <= rec["f1"] <= 1.0 and len(p) == len(r) == len(f) == 2


def test_summarize_folds_one_fold_has_no_spread_and_pools_the_confusion():
    cm = np.array([[90, 10], [5, 45]])
    rec, prf = fold_record(cm)
    s = metrics.summarize_folds("road", [0, ROAD], cm, [rec], [prf], [rec["oa"]], [rec["aa"]], 1)
    assert s["classifier"] == "road" and s["class_ids"] == [0, ROAD]
    assert s["confusion_matrix"] == cm.tolist() and s["class_support"] == [100, 50]
    assert s["n_folds"] == s["n_folds_scored"] == 1 and s["n_scored_tiles"] == 150
    assert s["oa_std"] is None and s["aa_std"] is None and s["f1_std"] is None      # one fold -> no spread
    assert all(sd is None for sd in s["class_f1_std"])
    assert abs(s["recall"] - s["average_accuracy"]) < 1e-12
    assert s["class_accuracy"] == [0.9, 0.9]


def test_summarize_folds_over_several_folds_reports_mean_and_population_std():
    cms = [np.array([[90, 10], [5, 45]]), np.array([[80, 20], [10, 40]]), np.array([[70, 30], [0, 50]])]
    recs, prfs = zip(*(fold_record(c) for c in cms))
    recs = [dict(r, fold=i + 1) for i, r in enumerate(recs)]
    s = metrics.summarize_folds("road", [0, ROAD], sum(cms), recs, list(prfs),
                                [r["oa"] for r in recs], [r["aa"] for r in recs], 3)
    oas = [r["oa"] for r in recs]
    assert abs(s["overall_accuracy"] - np.mean(oas)) < 1e-12 and abs(s["oa_std"] - np.std(oas)) < 1e-12
    f1s = [r["f1"] for r in recs]
    assert abs(s["f1"] - np.mean(f1s)) < 1e-12 and abs(s["f1_std"] - np.std(f1s)) < 1e-12
    for key in ("precision", "recall", "f1"):                       # per-class mean + std, one entry per class
        assert len(s[f"class_{key}"]) == len(s[f"class_{key}_std"]) == 2
    assert s["confusion_matrix"] == sum(cms).tolist()


def test_a_skipped_fold_does_not_count_and_all_skipped_raises():
    cm = np.array([[90, 10], [5, 45]])
    rec, prf = fold_record(cm)
    skipped = {"fold": 2, "skipped": "fewer than 2 classes", "oa": None}
    s = metrics.summarize_folds("road", [0, ROAD], cm, [rec, skipped], [prf], [rec["oa"]], [rec["aa"]], 2)
    assert s["n_folds"] == 2 and s["n_folds_scored"] == 1
    try:
        metrics.summarize_folds("road", [0, ROAD], np.zeros((2, 2), int), [skipped], [], [], [], 1)
    except ValueError as e:
        assert "skipped" in str(e) or "fold" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_class_absent_from_some_folds_is_averaged_over_the_folds_that_have_it():
    # class 12 appears in the test side of exactly one fold -> mean over that fold, std None
    mean, std = metrics._spread([np.array([1.0, 0.5, np.nan]), np.array([0.5, 0.5, 0.8]),
                                 np.array([0.75, np.nan, np.nan])])
    assert mean == [0.75, 0.5, 0.8]
    assert std[0] is not None and abs(std[0] - np.std([1.0, 0.5, 0.75])) < 1e-12
    assert std[1] == 0.0 and std[2] is None
    assert metrics._spread([np.array([np.nan])]) == ([None], [None])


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


def test_load_labels_reads_npy_and_rejects_non_2d():
    with tempfile.TemporaryDirectory() as d:
        np.save(Path(d) / "gt.npy", np.array([[0, 1], [2, 3]]))
        assert metrics.load_labels(Path(d) / "gt.npy").tolist() == [[0, 1], [2, 3]]
        np.save(Path(d) / "bad.npy", np.zeros((2, 2, 2)))
        try:
            metrics.load_labels(Path(d) / "bad.npy")
        except ValueError:
            return
    raise AssertionError("expected ValueError")


def test_save_report_writes_png_and_json_and_says_pixels_for_a_pixel_summary():
    cm = np.array([[90, 10], [5, 45]])
    rec, prf = fold_record(cm)
    s = metrics.summarize_folds("road", [0, ROAD], cm, [rec], [prf], [rec["oa"]], [rec["aa"]], 1)
    s.update(mse=0.01, mse_aligned=0.005, metric_unit="pixel", n_scored_px=150, evaluation="leave-one-scene-out")
    with tempfile.TemporaryDirectory() as d:
        png = metrics.save_report(s, d, title="test")
        assert png.exists() and png.stat().st_size > 5000
        assert json.loads((Path(d) / "metrics.json").read_text())["classifier"] == "road"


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
        assert len(plt.get_fignums()) == before                    # the figure was closed (no leak)


def test_save_loss_plot_draws_the_validation_curve_on_a_step_axis_with_its_spacing():
    recs = [{"fold": f"Scene{i}", "val_loss_curve": r["loss_curve"][:25], "loss_curve": r["loss_curve"]}
            for i, r in enumerate(_fake_folds(3), 1)]
    with tempfile.TemporaryDirectory() as d:
        png = metrics.save_loss_plot(recs, Path(d) / "val_loss.png", title="v", key="val_loss_curve", every=4)
        assert png is not None and png.stat().st_size > 5000
        assert metrics.save_loss_plot([{**r, "val_loss_curve": None} for r in recs], Path(d) / "n.png",
                                      key="val_loss_curve", every=4) is None      # no validation curve -> no file


def test_save_loss_plot_skips_folds_without_a_curve_and_returns_none_when_there_are_none():
    with tempfile.TemporaryDirectory() as d:
        assert metrics.save_loss_plot(_fake_folds(3, skipped=(2,)), Path(d) / "a.png") is not None
        assert metrics.save_loss_plot(_fake_folds(2, skipped=(1, 2)), Path(d) / "b.png") is None
        assert metrics.save_loss_plot([{"fold": 1}], Path(d) / "c.png") is None
        assert not (Path(d) / "b.png").exists() and not (Path(d) / "c.png").exists()


def test_save_loss_plot_handles_a_single_curve_thirteen_folds_and_a_one_step_curve():
    with tempfile.TemporaryDirectory() as d:
        assert metrics.save_loss_plot(_fake_folds(1), Path(d) / "one.png") is not None
        assert metrics.save_loss_plot(_fake_folds(13, steps=40), Path(d) / "thirteen.png") is not None   # > 8: grey
        assert metrics.save_loss_plot(_fake_folds(2, steps=1), Path(d) / "short.png") is not None


def test_scene_loss_plots_write_a_true_and_a_running_png_in_the_scene_folder():
    import matplotlib.pyplot as plt
    curve = _fake_folds(1)[0]["loss_curve"]
    with tempfile.TemporaryDirectory() as d:
        before = len(plt.get_fignums())
        paths = metrics.save_scene_loss_plots(curve, Path(d) / "SceneA", scene="SceneA", steps_per_epoch=12)
        assert set(paths) == {"true", "running"}
        assert paths["true"] == Path(d) / "SceneA" / "loss_curve_true.png"
        assert paths["running"] == Path(d) / "SceneA" / "loss_curve_running.png"
        assert all(p.exists() and p.stat().st_size > 5000 for p in paths.values())
        assert len(plt.get_fignums()) == before                     # figures closed
        assert metrics.save_scene_loss_plots(None, Path(d) / "x") == {} and not (Path(d) / "x").exists()   # skipped fold
        assert metrics.save_scene_loss_plots([], Path(d) / "y") == {} and not (Path(d) / "y").exists()


def test_average_loss_plots_write_two_pngs_and_leave_skipped_folds_out():
    with tempfile.TemporaryDirectory() as d:
        paths = metrics.save_average_loss_plots(_fake_folds(4, skipped=(3,)), Path(d))
        assert set(paths) == {"true", "running"}
        assert paths["true"] == Path(d) / "loss_average_true.png" and paths["running"] == Path(d) / "loss_average_running.png"
        assert all(p.exists() and p.stat().st_size > 5000 for p in paths.values())
        assert metrics.save_average_loss_plots(_fake_folds(2, skipped=(1, 2)), Path(d) / "none") == {}
        assert not (Path(d) / "none").exists()


def test_average_loss_plots_refuse_curves_of_different_lengths_instead_of_trimming():
    a, b = _fake_folds(1, steps=30)[0], _fake_folds(1, steps=40)[0]
    with tempfile.TemporaryDirectory() as d:
        try:
            metrics.save_average_loss_plots([a, b], Path(d))
        except ValueError as e:
            assert "different lengths" in str(e)
        else:
            raise AssertionError("expected ValueError")
        assert not list(Path(d).glob("*.png"))                      # nothing half-written


def test_the_average_plots_draw_the_step_by_step_mean_and_the_mean_of_the_running_means():
    # Capture what is drawn: patch _draw_loss to record the series it is given.
    drawn = []
    real = metrics._draw_loss

    def spy(ax, y, color, lw, label=None, band=None):
        drawn.append((np.asarray(y).copy(), None if band is None else (np.asarray(band[0]).copy(), np.asarray(band[1]).copy())))
        return real(ax, y, color, lw, label=label, band=band)
    metrics._draw_loss = spy
    try:
        folds = _fake_folds(3, steps=60)
        with tempfile.TemporaryDirectory() as d:
            metrics.save_average_loss_plots(folds, Path(d))
    finally:
        metrics._draw_loss = real
    curves = np.stack([np.asarray(f["loss_curve"]) for f in folds])
    win = metrics._running_window(60)
    (true_mean, true_band), (run_mean, run_band) = drawn
    assert np.allclose(true_mean, curves.mean(axis=0))                               # step-by-step mean of the true loss
    assert np.allclose(true_band[0], curves.min(axis=0)) and np.allclose(true_band[1], curves.max(axis=0))
    running = np.stack([metrics._trailing_mean(c, win) for c in curves])
    assert np.allclose(run_mean, running.mean(axis=0))                               # mean OF the running means ...
    assert not np.allclose(run_mean, metrics._trailing_mean(curves.mean(axis=0), win) + 0.01)   # (sanity: not an offset copy)
    assert np.allclose(run_band[0], running.min(axis=0)) and np.allclose(run_band[1], running.max(axis=0))
    # ... which for a trailing mean equals the running mean of the mean (the operation is linear) -- the
    # plot must still be built the stated way, so check both agree rather than assume it:
    assert np.allclose(run_mean, metrics._trailing_mean(curves.mean(axis=0), win))


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
