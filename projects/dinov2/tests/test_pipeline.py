"""
End-to-end CPU test: prepare_hs_benchmarks -> infer.py -> summarize_trial -> .xlsx.

A tiny conv layer stands in for DINOv2 (same interface: one 'patch token' per patch), so the
whole path runs on CPU in seconds with no weights. Needs numpy, torch, scikit-learn, scipy,
pillow, matplotlib and XlsxWriter + openpyxl (to read the workbook back).

  python tests/test_pipeline.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eodino import backbone  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeViT(torch.nn.Module):
    """Same call pattern as DINOv2: image in, (B, n_patches, C) patch tokens out."""

    def __init__(self, patch=14, dim=12):
        super().__init__()
        self.proj = torch.nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.patch = patch

    def get_intermediate_layers(self, x, n=1, reshape=False):
        h, w = x.shape[-2:]
        assert h % self.patch == 0 and w % self.patch == 0, f"{h}x{w} not a patch multiple"
        return [self.proj(x).flatten(2).transpose(1, 2)]


def synthetic_scene(h=203, w=131, seed=0):
    """Three colour regions (the 'classes') with an unlabeled seam between them; returns (rgb, gt).

    The seam is 16 rows wide (8 px either side of each boundary), wider than a 14 px patch,
    so some patches are mostly unlabeled and must be ignored by training and scoring.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    gt = np.zeros((h, w), dtype=np.int64)
    bands = [(0, h // 3, (200, 40, 40), 3), (h // 3, 2 * h // 3, (40, 200, 40), 7),
             (2 * h // 3, h, (40, 40, 200), 12)]
    for y0, y1, color, cid in bands:
        img[y0:y1] = color
        gt[y0 + 8:y1 - 8] = cid                                     # unlabeled seam between classes
    img = np.clip(img.astype(int) + rng.integers(-15, 15, img.shape), 1, 255).astype(np.uint8)
    return img, gt


def run_scene(tmp, name, patch=14, head="logreg", split=("70", "30", "1"), seed=0, h=203, w=131, trial="trial"):
    prep = load_script("prepare_hs_benchmarks")
    infer = load_script("infer")
    img, gt = synthetic_scene(h, w)
    root = Path(tmp) / "bench" / name
    info = prep.prepare_scene(img, gt, patch, root, name)

    backbone.load_backbone = lambda *a, **k: FakeViT(patch).eval()   # no hub download, no weights
    out = Path(tmp) / "out" / trial / name
    sys.argv = ["infer.py", "--data", str(root / "tiles"), "--labels", str(root / "labels"),
                "--patch-size", str(patch), "--head", head, "--mlp-hidden", "16",
                "--split", *split, "--seed", str(seed), "--out", str(out)]
    infer.main()
    return info, out


def test_prepare_scene_crops_and_reports():
    prep = load_script("prepare_hs_benchmarks")
    with tempfile.TemporaryDirectory() as tmp:
        img, gt = synthetic_scene(203, 131)
        root = Path(tmp) / "S"
        info = prep.prepare_scene(img, gt, 14, root, "S")
        assert info["kept_shape"] == [196, 126] and info["grid"] == [14, 9] and info["tiles"] == 126
        assert (info["removed_top"], info["removed_bottom"], info["removed_left"], info["removed_right"]) == (3, 4, 2, 3)
        assert info["removed_px"] == 203 * 131 - 196 * 126
        saved = np.asarray(Image.open(root / "tiles" / "S.png"))
        lab = np.load(root / "labels" / "S.npy")
        assert saved.shape[:2] == lab.shape == (196, 126)
        assert json.loads((root / "tiling.json").read_text())["removed_px"] == info["removed_px"]
        # leftover pieces from the old tiling scheme are cleaned up
        (root / "tiles" / "S_t0.png").write_bytes(b"x")
        prep.prepare_scene(img, gt, 14, root, "S")
        assert not (root / "tiles" / "S_t0.png").exists()


def test_infer_end_to_end_cv_and_workbook():
    from openpyxl import load_workbook
    summ = load_script("summarize_trial")
    with tempfile.TemporaryDirectory() as tmp:
        for name, (h, w) in {"SceneA": (203, 131), "SceneB": (150, 100)}.items():
            info, out = run_scene(tmp, name, h=h, w=w, trial="trialX")
            s = json.loads((out / "metrics.json").read_text())
            assert s["overall_accuracy"] > 0.9, s["overall_accuracy"]
            assert s["n_folds"] == 3 and s["n_folds_scored"] == 3
            assert s["patches_total"] == info["tiles"]
            assert s["tiling"]["removed_px"] == info["removed_px"]    # prepare-time crop is carried through
            assert s["tiling"]["original_shape"] == [h, w]
            assert (out / "metrics.png").exists() and (out / "split.json").exists()
            split = json.loads((out / "split.json").read_text())
            tested = sorted(i for fold in split["test_indices"] for i in fold)
            assert tested == list(range(info["tiles"]))              # CV tests every patch once
            assert len(list(out.glob(f"{name}.png"))) == 1           # one panel for the scene

        trial = out.parent
        sys.argv = ["summarize_trial.py", str(trial)]
        summ.main()
        wb = load_workbook(trial / "trialX.xlsx")
        assert wb.sheetnames == ["Overall", "overall_acc", "average_acc", "class_accuracy",
                                 "class_support", "per_fold", "confusion", "mse", "mse_aligned",
                                 "run_info"], wb.sheetnames
        ov = wb["Overall"]
        head = [c.value for c in ov[1]]
        rows = {r[0].value: dict(zip(head, [c.value for c in r])) for r in ov.iter_rows(min_row=2, max_row=3)}
        a = rows["SceneA"]
        assert a["px_removed"] == 203 * 131 - 196 * 126 and a["kept_shape"] == "196 x 126"
        assert a["original_shape"] == "203 x 131"
        assert a["train_tiles"] + a["test_tiles"] == a["patches_total"] == 126
        assert a["head"] == "logreg" and a["evaluation"] == "cross-validation" and a["folds scored"] == "3/3"
        assert a["removed_top"] == 3 and a["removed_bottom"] == 4 and a["removed_left"] == 2 and a["removed_right"] == 3
        text = " ".join(str(c.value) for r in ov.iter_rows() for c in r if c.value)
        assert "Pixels removed = border rows/columns cropped" in text   # the explanatory note
        pf = wb["per_fold"]
        assert pf.max_row == 1 + 3 * 2                                  # 3 folds x 2 scenes
        ca = wb["class_accuracy"]
        assert [c.value for c in ca[1]][1:] == [3, 7, 12]
        cm = wb["confusion"]
        assert "SceneA" in cm["A1"].value and cm.max_row >= 10
        assert wb["overall_acc"].max_column == 3 + 3                    # scene, mean, std + 3 folds


def test_infer_single_split_all_three_heads():
    for head in ("mlp", "logreg", "kmeans"):
        with tempfile.TemporaryDirectory() as tmp:
            info, out = run_scene(tmp, "S", head=head, split=("70", "30", "0"))
            s = json.loads((out / "metrics.json").read_text())
            assert s["classifier"] == head and s["n_folds"] == 1 and s["oa_std"] is None
            assert s["overall_accuracy"] > 0.85, (head, s["overall_accuracy"])
            rec = s["per_fold"][0]
            assert (rec["train_tiles"], rec["test_tiles"]) == (88, 38), rec   # 126 tiles at 70:30
            assert rec["labeled_test"] < rec["test_tiles"]                      # seams are unlabeled


def test_a_different_patch_size_changes_the_grid():
    with tempfile.TemporaryDirectory() as tmp:
        info, out = run_scene(tmp, "S", patch=7, head="logreg", split=("80", "20", "0"))
        s = json.loads((out / "metrics.json").read_text())
        assert info["kept_shape"] == [203, 126] and info["tiles"] == 29 * 18
        assert s["patches_total"] == 29 * 18 and s["patch_size"] == 7


def test_csv_fallback_when_xlsxwriter_missing():
    summ = load_script("summarize_trial")
    with tempfile.TemporaryDirectory() as tmp:
        _, out = run_scene(tmp, "S", trial="trialY", split=("70", "30", "0"))
        saved = sys.modules.get("xlsxwriter")
        sys.modules["xlsxwriter"] = None                                 # makes `import xlsxwriter` fail
        try:
            sys.argv = ["summarize_trial.py", str(out.parent)]
            summ.main()
        finally:
            if saved is not None:
                sys.modules["xlsxwriter"] = saved
            else:
                del sys.modules["xlsxwriter"]
        csv_file = out.parent / "trialY.csv"
        assert csv_file.exists() and "Overall" in csv_file.read_text()
        assert not (out.parent / "trialY.xlsx").exists()


def test_bad_options_fail_before_the_model_loads():
    infer = load_script("infer")
    calls = []
    backbone.load_backbone = lambda *a, **k: calls.append(1) or FakeViT()
    with tempfile.TemporaryDirectory() as tmp:
        for bad in (["--split", "70", "30", "2"], ["--split", "0", "30", "1"], ["--mlp-hidden", "abc"]):
            sys.argv = ["infer.py", "--data", tmp, "--labels", tmp, *bad]
            try:
                infer.main()
            except SystemExit as e:
                assert isinstance(e.code, str) and e.code, f"expected a message for {bad}, got {e.code!r}"
            else:
                raise AssertionError(f"expected SystemExit for {bad}")
    assert not calls, "the model was loaded before the options were checked"


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
