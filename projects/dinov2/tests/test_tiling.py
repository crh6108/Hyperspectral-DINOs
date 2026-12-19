"""
Plain-assert tests for eodino.tiling: the crop to whole patches (no pytest needed, no torch, no weights).

The split / CV-fold / per-patch-label tests moved to Old/tests/test_tiling.py with their code.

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


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
