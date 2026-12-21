"""
End-to-end CPU test: prepare_hs_benchmarks -> infer.py (leave-one-scene-out) -> summarize_trial -> .xlsx.

A tiny conv layer stands in for DINOv2 (same interface: one 'patch token' per patch), so the whole
path runs on CPU in seconds with no weights. Needs numpy, torch, scipy, pillow, matplotlib and
XlsxWriter + openpyxl (to read the workbook back).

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

# name -> (height, width, road class id). Different sizes and different road ids on purpose.
SCENES = {"SceneA": (203, 131, 1), "SceneB": (150, 100, 4), "SceneC": (170, 112, 2)}
STEPS = ["--decoder-epochs", "120", "--decoder-width", "8"]     # small and fast; 2 train scenes -> 240 steps (80 was not enough to learn)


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


def synthetic_scene(h, w, road_class, seed=0):
    """Three colour regions with an unlabeled seam between them; returns (rgb, gt).

    The middle (green) band is the ROAD and carries ``road_class``; the red and blue bands are other
    labeled classes. The seam is 16 rows wide (8 px either side of each boundary), wider than a 14 px
    patch, so some patches are mostly unlabeled.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    gt = np.zeros((h, w), dtype=np.int64)
    bands = [(0, h // 3, (200, 40, 40), road_class + 10), (h // 3, 2 * h // 3, (40, 200, 40), road_class),
             (2 * h // 3, h, (40, 40, 200), road_class + 11)]
    for y0, y1, color, cid in bands:
        img[y0:y1] = color
        gt[y0 + 8:y1 - 8] = cid                                     # unlabeled seam between classes
    img = np.clip(img.astype(int) + rng.integers(-15, 15, img.shape), 1, 255).astype(np.uint8)
    return img, gt


def prepare_all(tmp, scenes=SCENES, patch=14):
    """Write the prepared benchmark folders and the subset file; returns (bench dir, subset file)."""
    prep = load_script("prepare_hs_benchmarks")
    bench = Path(tmp) / "bench"
    for i, (name, (h, w, road)) in enumerate(scenes.items()):
        img, gt = synthetic_scene(h, w, road, seed=i)
        prep.prepare_scene(img, gt, patch, bench / name, name)
    subset = Path(tmp) / "subset.txt"
    subset.write_text("Road-test\n" + "".join(f"{n} ({r})\n" for n, (_, _, r) in scenes.items()))
    return bench, subset


def run_infer(tmp, extra=(), patch=14, trial="trial", scenes=SCENES, loader=None):
    infer = load_script("infer")
    bench, subset = prepare_all(tmp, scenes, patch)
    backbone.load_backbone = loader or (lambda *a, **k: FakeViT(patch).eval())   # no hub download, no weights
    out = Path(tmp) / "out" / trial
    sys.argv = ["infer.py", "--data", str(bench), "--subset", str(subset), "--patch-size", str(patch),
                "--out", str(out), *STEPS, *extra]
    infer.main()
    return bench, subset, out


def test_random_init_flag_loads_nothing_and_is_recorded():
    seen = {}

    def fake_load(*a, **k):
        seen.update(k)
        return FakeViT(14).eval()
    with tempfile.TemporaryDirectory() as tmp:
        bench, subset, out = run_infer(tmp, extra=["--random-init"], loader=fake_load)
        assert seen.get("random_init") is True and "checkpoint" not in seen   # no weights file requested
        s = json.loads((out / "SceneA" / "metrics.json").read_text())
        assert s["weights"] == "random init (untrained)"
        # a random init and a checkpoint contradict each other: refused before the model loads
        calls = []
        backbone.load_backbone = lambda *a, **k: calls.append(1) or FakeViT()
        sys.argv = ["infer.py", "--data", str(bench), "--subset", str(subset), "--random-init",
                    "--checkpoint", "x.pth"]
        try:
            load_script("infer").main()
        except SystemExit as e:
            assert isinstance(e.code, str) and "random-init" in e.code
        else:
            raise AssertionError("expected SystemExit")
        assert not calls


def test_prepare_scene_crops_and_reports():
    prep = load_script("prepare_hs_benchmarks")
    with tempfile.TemporaryDirectory() as tmp:
        img, gt = synthetic_scene(203, 131, 7)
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


def test_prepare_main_reads_the_road_subset_and_writes_one_folder_per_scene():
    from scipy.io import savemat
    prep = load_script("prepare_hs_benchmarks")
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp) / "raw", Path(tmp) / "bench"
        for scene, road in (("Pavia_University", 1), ("Trento", 6)):
            (raw / scene).mkdir(parents=True)
            h, w, b = 40, 30, 5
            savemat(raw / scene / f"{scene}_data.mat", {"data": rng.random((h, w, b)).astype(np.float32) + 0.1})
            gt = np.zeros((h, w), np.uint8)
            gt[5:20, 5:20] = road
            gt[22:35, 5:25] = road + 1
            savemat(raw / scene / f"{scene}_gt.mat", {"gt": gt})
        subset = Path(tmp) / "subset.txt"
        subset.write_text("X\nPavia_University (1)\nTrento (6)\n")
        sys.argv = ["prepare_hs_benchmarks.py", "--raw", str(raw), "--out", str(out), "--patch-size", "7",
                    "--road-subset", str(subset)]
        prep.main()
        for scene in ("Pavia_University", "Trento"):
            assert (out / scene / "tiles" / f"{scene}.png").is_file()
            lab = np.load(out / scene / "labels" / f"{scene}.npy")
            assert lab.shape == (35, 28) and set(np.unique(lab)) == {0, 1 if scene.startswith("P") else 6,
                                                                     2 if scene.startswith("P") else 7}
        # a scene folder without exactly one cube + one GT is refused with a message
        (raw / "Trento" / "extra_data.mat").write_bytes(b"x")
        try:
            prep.main()
        except SystemExit as e:
            assert isinstance(e.code, str) and "Trento" in e.code
        else:
            raise AssertionError("expected SystemExit")


def test_infer_loso_end_to_end_and_workbook():
    from openpyxl import load_workbook
    summ = load_script("summarize_trial")
    with tempfile.TemporaryDirectory() as tmp:
        bench, subset, out = run_infer(tmp, trial="trialX")
        loso = json.loads((out / "loso.json").read_text())
        assert loso["scheme"] == "leave-one-scene-out" and loso["scenes"] == list(SCENES)
        assert loso["road_class"] == {n: r for n, (_, _, r) in SCENES.items()}
        assert (out / "loss.png").exists() and (out / "loss.png").stat().st_size > 5000   # ONE plot, every fold on it
        for f in ("loss_average_true.png", "loss_average_running.png"):                    # fold averages: next to the workbook
            assert (out / f).exists() and (out / f).stat().st_size > 5000, f
        for name in SCENES:                                                                 # each fold's own two plots
            for f in ("loss_curve_true.png", "loss_curve_running.png"):
                assert (out / name / f).exists() and (out / name / f).stat().st_size > 5000, (name, f)
        for name, (h, w, road) in SCENES.items():
            d = out / name
            s = json.loads((d / "metrics.json").read_text())
            assert s["evaluation"] == "leave-one-scene-out" and s["road_class"] == road
            assert s["split"]["held_out"] == name and name not in s["split"]["train_scenes"]
            assert sorted(s["split"]["train_scenes"] + [name]) == sorted(SCENES)
            assert s["n_folds"] == s["n_folds_scored"] == 1 and s["metric_unit"] == "pixel"
            assert s["class_ids"] == [0, road]
            assert s["overall_accuracy"] > 0.8, (name, s["overall_accuracy"])
            assert len(s["per_fold"][0]["loss_curve"]) == 120 * 2                   # one loss per step: epochs x 2 train scenes
            assert s["tiling"]["original_shape"] == [h, w]                          # prepare-time crop carried through
            assert s["tiling"]["removed_px"] == h * w - s["tiling"]["kept_shape"][0] * s["tiling"]["kept_shape"][1]
            for f in ("metrics.png", f"{name}.png", "road_pred.png", "road_gt.png", "road_compare.png", "road_pred.npy"):
                assert (d / f).exists(), (name, f)
            gt_png = np.asarray(Image.open(d / "road_gt.png"))
            cropped = np.load(bench / name / "labels" / f"{name}.npy")
            assert ((gt_png == 255) == (cropped == road)).all()                     # GT mask = exactly this scene's road class
            # the validation scene is predicted EVERYWHERE (all pixels), not only where it is labeled
            assert (np.load(d / "road_pred.npy").shape == cropped.shape)

        sys.argv = ["summarize_trial.py", str(out)]
        summ.main()
        wb = load_workbook(out / "trialX.xlsx")
        assert wb.sheetnames == ["Overall", *SCENES, "run_info"], wb.sheetnames
        ov = wb["Overall"]
        head = [c.value for c in ov[1]]
        rows = {r[0].value: dict(zip(head, [c.value for c in r])) for r in ov.iter_rows(min_row=2, max_row=5)}
        a = rows["SceneA"]
        assert a["head"] == "road" and a["road class"] == 1 and a["evaluation"] == "leave-one-scene-out"
        assert a["folds scored"] == "1/1" and a["train scenes"] == 2
        assert a["original_shape"] == "203 x 131" and a["px_removed"] == 203 * 131 - 196 * 126
        for col in ("OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)"):
            assert re.fullmatch(r"\d\.\d{4}", a[col]), (col, a[col])               # one scene = one fold: no std
        mean = rows["MEAN over 3 scenes"]                                          # the LOSO headline: mean ± std ACROSS scenes
        assert mean["evaluation"] == "leave-one-scene-out"
        for col in ("OA", "AA", "Precision (macro)", "Recall (macro)", "F1 (macro)"):
            assert re.fullmatch(r"\d\.\d{4} ± \d\.\d{4}", mean[col]), (col, mean[col])
        ms = json.loads((out / "SceneA" / "metrics.json").read_text())
        oas = [json.loads((out / n / "metrics.json").read_text())["overall_accuracy"] for n in SCENES]
        assert mean["OA"] == f"{np.mean(oas):.4f} ± {np.std(oas):.4f}"             # population std, as documented
        assert abs(ms["overall_accuracy"] - float(a["OA"])) < 1e-4
        text = " ".join(str(c.value) for r in ov.iter_rows() for c in r if c.value)
        assert "Leave-one-scene-out" in text and "Pixels removed = border rows/columns cropped" in text

        sa = wb["SceneA"]                                                          # a scene's own sheet
        cells = [[c.value for c in r] for r in sa.iter_rows()]
        flat = " ".join(str(v) for r in cells for v in r if v is not None)
        assert "Confusion matrix" in flat and "classes missing from train" in flat and "validation" in flat
        start = next(i for i, r in enumerate(cells) if r[0] == "class id")
        assert cells[start][2:5] == ["Recall", "Precision", "F1"]
        assert [r[0] for r in cells[start + 1:start + 3]] == [0, 1]                # not-road, then this scene's road class
        fold_hdr = next(i for i, r in enumerate(cells) if r[0] == "fold")
        assert [r[1] for r in cells[fold_hdr + 1:] if r[0] is not None] == ["SceneA"]


def test_only_runs_a_subset_and_the_subset_is_the_whole_pool():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, out = run_infer(tmp, extra=["--only", "SceneA", "SceneC"])
        assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["SceneA", "SceneC"]
        s = json.loads((out / "SceneA" / "metrics.json").read_text())
        assert s["split"]["train_scenes"] == ["SceneC"]                            # SceneB is not in the pool at all


def test_a_different_patch_size_changes_the_grid():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, out = run_infer(tmp, patch=7, scenes={"SceneA": (203, 131, 1), "SceneB": (150, 100, 4)})
        s = json.loads((out / "SceneA" / "metrics.json").read_text())
        assert s["tiling"]["kept_shape"] == [203, 126] and s["patches_total"] == 29 * 18 and s["patch_size"] == 7
        assert s["road_decoder"]["upsample_factors"] == [7]


def test_csv_fallback_when_xlsxwriter_missing():
    summ = load_script("summarize_trial")
    with tempfile.TemporaryDirectory() as tmp:
        _, _, out = run_infer(tmp, trial="trialY", extra=["--only", "SceneA", "SceneB"])
        saved = sys.modules.get("xlsxwriter")
        sys.modules["xlsxwriter"] = None                                 # makes `import xlsxwriter` fail
        try:
            sys.argv = ["summarize_trial.py", str(out)]
            summ.main()
        finally:
            if saved is not None:
                sys.modules["xlsxwriter"] = saved
            else:
                del sys.modules["xlsxwriter"]
        csv_file = out / "trialY.csv"
        assert csv_file.exists() and "Overall" in csv_file.read_text(encoding="utf-8-sig")
        assert not (out / "trialY.xlsx").exists()


def test_old_metrics_json_without_prf_or_loso_fields_still_summarizes():
    from openpyxl import load_workbook
    summ = load_script("summarize_trial")
    with tempfile.TemporaryDirectory() as tmp:
        _, _, out = run_infer(tmp, trial="trialZ", extra=["--only", "SceneA", "SceneB"])
        for name in ("SceneA", "SceneB"):
            f = out / name / "metrics.json"
            s = json.loads(f.read_text())
            for k in [k for k in s if k.startswith(("class_precision", "class_recall", "class_f1"))
                      or k in ("precision", "recall", "f1", "precision_std", "recall_std", "f1_std", "evaluation")]:
                del s[k]
            f.write_text(json.dumps(s))
        sys.argv = ["summarize_trial.py", str(out)]
        summ.main()
        wb = load_workbook(out / "trialZ.xlsx")
        head = [c.value for c in wb["Overall"][1]]
        row = dict(zip(head, [c.value for c in wb["Overall"][2]]))
        assert re.fullmatch(r"\d\.\d{4}", row["Precision (macro)"])               # rebuilt from the confusion matrix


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


def test_bad_options_fail_before_the_model_loads():
    infer = load_script("infer")
    calls = []
    backbone.load_backbone = lambda *a, **k: calls.append(1) or FakeViT()
    with tempfile.TemporaryDirectory() as tmp:
        bench, subset = prepare_all(tmp)
        base = ["infer.py", "--data", str(bench), "--subset", str(subset)]
        cases = {"--only name not in the subset": ["--only", "Nowhere"],
                 "a single scene is not a leave-one-out pool": ["--only", "SceneA"],
                 "zero decoder epochs": ["--decoder-epochs", "0"],
                 "a tiny decoder": ["--decoder-width", "2"],
                 "random init + checkpoint": ["--random-init", "--checkpoint", "x.pth"]}
        for why, bad in cases.items():
            sys.argv = base + bad
            try:
                infer.main()
            except SystemExit as e:
                assert isinstance(e.code, str) and e.code, f"expected a message for {why}, got {e.code!r}"
            else:
                raise AssertionError(f"expected SystemExit for {why}")
        sys.argv = ["infer.py", "--data", str(Path(tmp) / "empty"), "--subset", str(subset)]   # nothing prepared
        try:
            infer.main()
        except SystemExit as e:
            assert isinstance(e.code, str) and "at least 2" in e.code
        else:
            raise AssertionError("expected SystemExit for no prepared scenes")
    assert not calls, "the model was loaded before the options were checked"


def test_a_scene_whose_road_class_is_absent_from_its_labels_is_refused():
    infer = load_script("infer")
    with tempfile.TemporaryDirectory() as tmp:
        bench, subset = prepare_all(tmp)
        subset.write_text("X\nSceneA (99)\nSceneB (4)\nSceneC (2)\n")                    # SceneA has no class 99
        backbone.load_backbone = lambda *a, **k: FakeViT(14).eval()
        sys.argv = ["infer.py", "--data", str(bench), "--subset", str(subset), "--out", str(Path(tmp) / "o"), *STEPS]
        try:
            infer.main()
        except SystemExit as e:
            assert isinstance(e.code, str) and "SceneA" in e.code and "99" in e.code
        else:
            raise AssertionError("expected SystemExit")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
