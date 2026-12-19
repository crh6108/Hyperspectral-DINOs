"""
End-to-end CPU test: prepare_hs_benchmarks -> infer.py -> summarize_trial -> .xlsx.

A tiny conv layer stands in for DINOv2 (same interface: one 'patch token' per patch), so the
whole path runs on CPU in seconds with no weights. Needs numpy, torch, scikit-learn, scipy,
pillow, matplotlib and XlsxWriter + openpyxl (to read the workbook back).

  python tests/test_pipeline.py
"""
import importlib.util
import json
import re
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


def run_scene(tmp, name, patch=14, head="logreg", split=("70", "30", "1"), seed=0, h=203, w=131, trial="trial",
              extra=()):
    prep = load_script("prepare_hs_benchmarks")
    infer = load_script("infer")
    img, gt = synthetic_scene(h, w)
    root = Path(tmp) / "bench" / name
    info = prep.prepare_scene(img, gt, patch, root, name)

    backbone.load_backbone = lambda *a, **k: FakeViT(patch).eval()   # no hub download, no weights
    out = Path(tmp) / "out" / trial / name
    sys.argv = ["infer.py", "--data", str(root / "tiles"), "--labels", str(root / "labels"),
                "--patch-size", str(patch), "--head", head, "--mlp-hidden", "16",
                "--split", *split, "--seed", str(seed), "--out", str(out), *extra]
    infer.main()
    return info, out


def test_random_init_flag_loads_nothing_and_is_recorded():
    seen = {}
    with tempfile.TemporaryDirectory() as tmp:
        def fake_load(*a, **k):
            seen.update(k)
            return FakeViT(14).eval()
        info, out = run_scene(tmp, "S", split=("70", "30", "0"), extra=["--random-init"])
        # run_scene installs its own stand-in loader, so check what infer asked for via a second pass
        infer = load_script("infer")
        backbone.load_backbone = fake_load
        sys.argv = ["infer.py", "--data", str(Path(tmp) / "bench" / "S" / "tiles"), "--labels",
                    str(Path(tmp) / "bench" / "S" / "labels"), "--head", "logreg", "--split", "70", "30", "0",
                    "--random-init", "--out", str(Path(tmp) / "out2")]
        infer.main()
        assert seen.get("random_init") is True and "checkpoint" not in seen   # no weights file requested
        s = json.loads((out / "metrics.json").read_text())
        assert s["weights"] == "random init (untrained)"
        # a random init and a checkpoint contradict each other: refused before the model loads
        calls = []
        backbone.load_backbone = lambda *a, **k: calls.append(1) or FakeViT()
        sys.argv = ["infer.py", "--data", str(Path(tmp) / "bench" / "S" / "tiles"), "--labels",
                    str(Path(tmp) / "bench" / "S" / "labels"), "--random-init", "--checkpoint", "x.pth"]
        try:
            infer.main()
        except SystemExit as e:
            assert isinstance(e.code, str) and "random-init" in e.code
        else:
            raise AssertionError("expected SystemExit")
        assert not calls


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


def test_prepare_handles_band_first_cubes_and_files_with_several_arrays():
    prep = load_script("prepare_hs_benchmarks")
    cube = np.random.default_rng(0).random((6, 20, 30)).astype(np.float32)        # (B, H, W) like Muufl / Trento
    assert prep.orient_cube(cube, (20, 30)).shape == (20, 30, 6)
    assert prep.orient_cube(np.moveaxis(cube, 0, -1), (20, 30)).shape == (20, 30, 6)   # already (H, W, B): untouched
    both = {"data": cube, "gt": cube.copy()}                                      # like the WHU-Hi cube files
    assert prep.pick(both, 3, "x", prefer=("data",)) is both["data"]
    gts = {"data": np.zeros((20, 30)), "gt": np.ones((20, 30))}                   # ... and their GT files
    assert prep.pick(gts, 2, "x", prefer=("gt",)) is gts["gt"]
    try:
        prep.pick(gts, 2, "x")                                                    # ambiguous and no preference: refuse
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    assert prep.pick({"only": cube}, 3, "x") is cube                              # the single-array case is unchanged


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
        # one sheet per benchmark, between the overview and the run info
        assert wb.sheetnames == ["Overall", "SceneA", "SceneB", "run_info"], wb.sheetnames
        ov = wb["Overall"]
        head = [c.value for c in ov[1]]
        rows = {r[0].value: dict(zip(head, [c.value for c in r])) for r in ov.iter_rows(min_row=2, max_row=3)}
        a = rows["SceneA"]
        assert a["px_removed"] == 203 * 131 - 196 * 126 and a["kept_shape"] == "196 x 126"
        assert a["original_shape"] == "203 x 131"
        assert a["train_tiles"] + a["test_tiles"] == a["patches_total"] == 126
        assert a["head"] == "logreg" and a["evaluation"] == "cross-validation" and a["folds scored"] == "3/3"
        assert a["removed_top"] == 3 and a["removed_bottom"] == 4 and a["removed_left"] == 2 and a["removed_right"] == 3
        # std shares the cell with its mean: "0.9876 ± 0.0123", for every headline metric
        for col in ("OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)"):
            assert re.fullmatch(r"\d\.\d{4} ± \d\.\d{4}", a[col]), (col, a[col])
        text = " ".join(str(c.value) for r in ov.iter_rows() for c in r if c.value)
        assert "Pixels removed = border rows/columns cropped" in text   # the explanatory note

        sa = wb["SceneA"]                                               # a benchmark's own sheet
        cells = [[c.value for c in r] for r in sa.iter_rows()]
        flat = " ".join(str(v) for r in cells for v in r if v is not None)
        assert "Confusion matrix" in flat and "classes missing from train" in flat
        start = next(i for i, r in enumerate(cells) if r[0] == "class id")
        assert cells[start][2:5] == ["Recall", "Precision", "F1"]
        per_class = cells[start + 1:start + 4]
        assert [r[0] for r in per_class] == [3, 7, 12]                  # one row per class id
        for r in per_class:
            assert all(re.fullmatch(r"\d\.\d{4} ± \d\.\d{4}", r[j]) for j in (2, 3, 4)), r
        fold_hdr = next(i for i, r in enumerate(cells) if r[0] == "fold")
        assert len([r for r in cells[fold_hdr + 1:] if r[0] is not None]) == 3   # 3 folds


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


def test_single_split_workbook_has_bare_means_and_old_json_still_summarizes():
    from openpyxl import load_workbook
    summ = load_script("summarize_trial")
    with tempfile.TemporaryDirectory() as tmp:
        _, out = run_scene(tmp, "OneSplit", trial="trialZ", split=("70", "30", "0"))
        # an older metrics.json (no precision / recall / f1 keys) must still produce a workbook
        s = json.loads((out / "metrics.json").read_text())
        for k in [k for k in s if k.startswith(("class_precision", "class_recall", "class_f1"))
                  or k in ("precision", "recall", "f1", "precision_std", "recall_std", "f1_std")]:
            del s[k]
        (out / "metrics.json").write_text(json.dumps(s))
        sys.argv = ["summarize_trial.py", str(out.parent)]
        summ.main()
        wb = load_workbook(out.parent / "trialZ.xlsx")
        ov = wb["Overall"]
        head = [c.value for c in ov[1]]
        row = dict(zip(head, [c.value for c in ov[2]]))
        for col in ("OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)"):
            assert re.fullmatch(r"\d\.\d{4}", row[col]), (col, row[col])   # one split -> no ± part


def test_sheet_names_are_valid_and_unique():
    summ = load_script("summarize_trial")
    taken = {"overall", "run_info"}
    names = [summ.sheet_name(n, taken) for n in
             ("Overall", "Salinas", "salinas", "A/B:C", "x" * 40, "x" * 40)]
    assert len({n.lower() for n in names}) == len(names)
    assert all(len(n) <= 31 and not re.search(r"[\[\]:*?/\\]", n) for n in names)


def test_road_subset_parsing():
    from eodino import roads
    sub = roads.load_subset()                                   # the shipped configs/HS-SingleScene-RoadDet.txt
    assert len(sub) == 13 and sub["Pavia_Center"] == 3 and sub["Pavia_University"] == 1
    assert (sub["WHU-Hi-HanChuan"], sub["WHU-Hi-HongHu"], sub["Chikusei"]) == (14, 2, 5)
    assert set(sub) == set(roads.KNOWN_FILES)                   # every scene has a known file pair
    assert roads.canonical("Pavia_center") == "Pavia_Center"
    assert roads.folder_candidates("Pavia_center") == ["Pavia_Center", "Pavia Center"]


def test_road_head_saves_binary_masks_per_scene():
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        prep = load_script("prepare_hs_benchmarks")
        infer = load_script("infer")
        img, gt = synthetic_scene()
        root = Path(tmp) / "bench" / "S"
        info = prep.prepare_scene(img, gt, 14, root, "S")
        backbone.load_backbone = lambda *a, **k: FakeViT(14).eval()
        out = Path(tmp) / "out" / "S"
        base = ["infer.py", "--data", str(root / "tiles"), "--labels", str(root / "labels"),
                "--patch-size", "14", "--head", "road", "--split", "70", "30", "1", "--out", str(out)]
        sys.argv = base + ["--road-class", "7"]
        infer.main()
        pred, gt_png = (np.asarray(Image.open(out / f"road_{n}.png")) for n in ("pred", "gt"))
        cropped = np.load(root / "labels" / "S.npy")
        assert pred.shape == gt_png.shape == cropped.shape == (196, 126)
        assert set(np.unique(pred)) <= {0, 255} and set(np.unique(gt_png)) <= {0, 255}
        assert ((gt_png == 255) == (cropped == 7)).all()          # GT mask is exactly the road class
        assert (pred == 255).any()                                # predicted some road
        assert (out / "road_compare.png").exists() and (out / "road_pred.npy").exists()
        s = json.loads((out / "metrics.json").read_text())
        assert s["road_class"] == 7                               # normal metrics still written
        # decoder run: scored per PIXEL as road / not-road, not per tile
        assert s["metric_unit"] == "pixel" and s["class_ids"] == [0, 7] and s["n_folds_scored"] == 3
        assert s["n_scored_px"] == sum(map(sum, s["confusion_matrix"])) > 0
        assert s["road_decoder"]["upsample_factors"] == [2, 7] and s["road_decoder"]["spectral_channels"] == 3
        assert s["overall_accuracy"] > 0.95, s["overall_accuracy"]
        assert s["class_accuracy"][1] > 0.95                      # road recall (class 7)
        # every pixel was in some test patch under CV, so the mask covers the whole scene
        assert (np.load(out / "road_pred.npy").shape == cropped.shape)
        # a class that is not in the GT, or no class at all, is refused before the model loads
        for extra in (["--road-class", "99"], []):
            sys.argv = base + extra
            try:
                infer.main()
            except SystemExit as e:
                assert isinstance(e.code, str) and "road" in e.code
            else:
                raise AssertionError(f"expected SystemExit for {extra}")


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
