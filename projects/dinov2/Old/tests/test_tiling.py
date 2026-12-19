"""
Plain-assert tests for eodino.tiling (no pytest needed, no torch, no weights).

  python tests/test_tiling.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import tiling  # noqa: E402


def test_salinas_crop_matches_the_worked_example():
    c = tiling.crop_box(512, 217, 14)
    assert (c.kept_h, c.kept_w) == (504, 210)
    assert (c.top, c.bottom, c.left, c.right) == (4, 4, 3, 4)       # odd pixel -> bottom/right
    assert c.grid == (36, 15) and c.grid[0] * c.grid[1] == 540
    assert c.removed_px == 512 * 217 - 504 * 210 == 5264
    assert abs(c.to_dict()["removed_pct"] - 4.737) < 0.01           # about 5% loss


def test_crop_is_a_noop_when_already_divisible():
    c = tiling.crop_box(140, 98, 14)
    assert c.removed_px == 0 and (c.top, c.bottom, c.left, c.right) == (0, 0, 0, 0)


def test_crop_keeps_image_and_labels_aligned():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (50, 33, 3), dtype=np.uint8)
    gt = rng.integers(0, 4, (50, 33))
    c = tiling.crop_box(50, 33, 7)
    assert c.apply(img).shape[:2] == c.apply(gt).shape == (49, 28)
    # a marker pixel must land at the same place in both crops
    img2, gt2 = img.copy(), gt.copy()
    img2[10, 10], gt2[10, 10] = (1, 2, 3), 99
    ci, cg = c.apply(img2), c.apply(gt2)
    y, x = np.argwhere(cg == 99)[0]
    assert tuple(ci[y, x]) == (1, 2, 3)


def test_crop_rejects_images_smaller_than_a_patch():
    try:
        tiling.crop_box(10, 400, 14)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_summarize_crops_adds_prepare_time_and_run_time_removal():
    prep = tiling.crop_box(512, 217, 14).to_dict()                  # what prepare_hs_benchmarks saved
    runtime = tiling.crop_box(504, 210, 14)                         # run-time crop of the saved image: no-op
    s = tiling.summarize_crops([runtime], prepared=prep)
    assert s["original_shape"] == [512, 217] and s["kept_shape"] == [504, 210]
    assert (s["removed_top"], s["removed_bottom"], s["removed_left"], s["removed_right"]) == (4, 4, 3, 4)
    assert s["removed_px"] == 5264 and abs(s["removed_pct"] - 4.737) < 0.01
    # without a prepared file, the run-time crop alone is reported
    raw = tiling.summarize_crops([tiling.crop_box(512, 217, 14)])
    assert raw["removed_px"] == 5264 and raw["original_shape"] == [512, 217]
    # a further run-time crop (e.g. a different --patch-size) stacks on top of the prepared one
    again = tiling.summarize_crops([tiling.crop_box(504, 210, 11)], prepared=prep)
    assert again["kept_shape"] == [495, 209] and again["original_shape"] == [512, 217]
    assert again["removed_px"] == 512 * 217 - 495 * 209


def test_summarize_crops_several_images():
    s = tiling.summarize_crops([tiling.crop_box(30, 30, 14), tiling.crop_box(50, 20, 14)])
    assert s["n_images"] == 2 and s["original_shape"] is None and s["kept_shape"] is None
    assert s["removed_px"] == (900 - 28 * 28) + (1000 - 42 * 14)


def test_split_540_patches_at_70_30():
    tr, te = tiling.split_patches(540, 70, 30, seed=0)
    assert (len(tr), len(te)) == (378, 162)
    assert not set(tr) & set(te) and len(set(tr) | set(te)) == 540


def test_split_ties_go_to_test():
    for n, want_test in [(5, 2), (15, 5), (25, 8), (10, 3)]:        # 1.5->2, 4.5->5, 7.5->8, 3.0->3
        tr, te = tiling.split_patches(n, 70, 30, seed=1)
        assert len(te) == want_test and len(tr) == n - want_test, (n, len(tr), len(te))


def test_split_keeps_at_least_one_per_side():
    tr, te = tiling.split_patches(2, 99, 1, seed=0)
    assert (len(tr), len(te)) == (1, 1)


def test_split_is_seeded():
    a = tiling.split_patches(100, 70, 30, seed=3)
    b = tiling.split_patches(100, 70, 30, seed=3)
    c = tiling.split_patches(100, 70, 30, seed=4)
    assert all((x == y).all() for x, y in zip(a, b))
    assert not (a[1] == c[1]).all()


def test_no_cv_is_a_single_fold():
    folds = tiling.make_folds(100, 70, 30, cv=0, seed=0)
    assert len(folds) == 1 and (len(folds[0][0]), len(folds[0][1])) == (70, 30)


def test_cv_tests_every_patch_exactly_once():
    n = 541
    folds = tiling.make_folds(n, 70, 30, cv=1, seed=0)
    assert len(folds) == 3                                          # round(1 / 0.3) = 3
    seen = np.concatenate([te for _, te in folds])
    assert sorted(seen.tolist()) == list(range(n))
    for tr, te in folds:
        assert not set(tr) & set(te) and len(tr) + len(te) == n
    sizes = [len(te) for _, te in folds]
    assert max(sizes) - min(sizes) <= 1


def test_cv_fold_count_follows_the_ratio():
    assert len(tiling.make_folds(100, 80, 20, cv=1)) == 5
    assert len(tiling.make_folds(100, 90, 10, cv=1)) == 10
    assert len(tiling.make_folds(100, 50, 50, cv=1)) == 2
    assert len(tiling.make_folds(4, 90, 10, cv=1)) == 4             # clamped to n


def test_patch_labels_majority_fraction_and_purity():
    p = 4
    gt = np.zeros((8, 12), dtype=np.int64)                          # grid 2 x 3
    gt[0:4, 0:4] = 5                                                # patch 0: all class 5
    gt[0:4, 4:8] = 7                                                # patch 1: 12 px of 7 ...
    gt[0:1, 4:8] = 5                                                #   ... and 4 px of 5
    gt[0:4, 8:12][:1, :] = 5                                        # patch 2: only 4/16 labeled
    gt[4:8, 0:4] = 5                                                # patch 3: 8 of 5 ...
    gt[4:6, 0:4] = 7                                                #   ... and 8 of 7 -> tie
    labels, purity = tiling.patch_labels(gt, p, class_ids=[5, 7])
    assert labels.tolist() == [5, 7, -1, 5, -1, -1]                 # tie -> lowest id; sparse -> -1
    assert purity[0] == 1.0
    assert abs(purity[1] - 12 / 16) < 1e-9
    assert abs(purity[3] - 0.5) < 1e-9


def test_patch_labels_needs_a_cropped_raster():
    try:
        tiling.patch_labels(np.zeros((9, 8), dtype=np.int64), 4, [1])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_patch_labels_order_matches_row_major_tokens():
    gt = np.zeros((4, 8), dtype=np.int64)
    gt[:, 4:] = 2                                                   # right patch is class 2
    labels, _ = tiling.patch_labels(gt, 4, [1, 2])
    assert labels.tolist() == [-1, 2]                               # left unlabeled, right = 2


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
