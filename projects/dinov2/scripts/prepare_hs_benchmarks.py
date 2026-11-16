"""
Turn the raw HS benchmark cubes in s3://.../crh6108/HS-SingleScene/ into the
3-channel PCA images + matching GT rasters that scripts/infer.py consumes.

Per scene:  cube (H,W,B) -> PCA to 3 comps -> per-channel 2-98 pct stretch to
uint8 [1,255] (0 is reserved for background, i.e. all-zero spectra) -> trim the border
so height and width are multiples of --patch-size. Writes

  <out>/<Scene>/tiles/<Scene>.png      3-channel PCA image, cropped
  <out>/<Scene>/labels/<Scene>.npy     GT raster, cropped the same way (0 = unlabeled) -- omitted if no GT
  <out>/<Scene>/tiling.json            what was cropped (original/kept size, pixels removed per side)

Why one image per scene (the old script cut each scene into 1-6 big pieces): in this
project a "tile" is one PATCH, the patch-size x patch-size square DINOv2 turns into one
embedding. infer.py gives the whole cropped scene to DINOv2 once and splits those PATCHES
into train / test, so no cutting into smaller files is needed here. The only thing done
to the scene is the centered crop, which is why the pixels it removes are reported.

Label files share the image stem, which is what ``infer.py --labels <dir>`` matches on.

  python scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench --patch-size 14
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Make `import eodino` work when this file is run directly (the package lives in ../src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import tiling  # noqa: E402

# scene -> (cube file, gt file or None)
SCENES = {
    "Botswana":    ("Botswana.mat", "Botswana_gt.mat"),
    "Houston13":   ("Houston13.mat", "Houston13_7gt.mat"),
    "Houston18":   ("Houston18.mat", "Houston18_7gt.mat"),
    "IndianPines": ("Indian_pines_corrected.mat", "Indian_pines_gt.mat"),
    "KSC":         ("KSC.mat", None),              # no GT in the bucket
    "PaviaU":      ("PaviaU.mat", "PaviaU_gt.mat"),
    "Salinas":     ("Salinas_corrected.mat", "Salinas_gt.mat"),
}


def read_mat(path: Path) -> dict[str, np.ndarray]:
    """All arrays in a .mat (v5 or v7.3/HDF5) in MATLAB axis order."""
    try:
        from scipy.io import loadmat
        d = loadmat(path)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:                       # v7.3 -> HDF5, axes come reversed
        import h5py
        with h5py.File(path) as h:
            return {k: np.asarray(h[k]).T for k in h if not k.startswith("#")}


def pick(arrs: dict[str, np.ndarray], ndim: int, what: str, prefer: tuple[str, ...] = ()) -> np.ndarray:
    """The array in the file with ``ndim`` dimensions (cube = 3, labels = 2).

    Normally exactly one array fits. A file that carries several (the WHU-Hi files hold both a
    ``data`` and a ``gt`` array) is resolved by the first name in ``prefer`` that is among them.
    """
    c = {k: v for k, v in arrs.items() if v.ndim == ndim}
    if len(c) == 1:
        return next(iter(c.values()))
    named = [k for k in prefer if k in c]
    if named:
        return c[named[0]]
    raise ValueError(f"{what}: expected one {ndim}-D array (or one named {list(prefer)}), "
                     f"found { {k: v.shape for k, v in arrs.items()} }")


def orient_cube(cube: np.ndarray, gt_shape: tuple[int, int]) -> np.ndarray:
    """Return the cube as (H, W, B). Some files (Muufl, Trento) store it band-first, (B, H, W)."""
    if cube.shape[:2] != gt_shape and cube.shape[1:] == gt_shape:
        return np.moveaxis(cube, 0, -1)
    return cube


def cube_to_pca_rgb(cube: np.ndarray) -> np.ndarray:
    """(H,W,B) -> (H,W,3) uint8 in [1,255]; all-zero spectra -> 0 (background)."""
    h, w, b = cube.shape
    x = np.nan_to_num(cube.reshape(-1, b).astype(np.float32))      # one row per pixel
    valid = (x != 0).any(axis=1)                                   # False = all-zero background
    fit = x[valid]
    mean = fit.mean(axis=0)
    cov = (fit - mean).T @ (fit - mean) / max(len(fit) - 1, 1)     # band-to-band covariance
    _, vecs = np.linalg.eigh(cov)                                  # ascending eigenvalues
    comps = (x - mean) @ vecs[:, ::-1][:, :3]                      # keep the 3 biggest directions
    out = np.zeros((h * w, 3), dtype=np.uint8)
    for k in range(3):
        lo, hi = np.percentile(comps[valid, k], [2, 98])           # ignore the extreme 2% each end
        out[:, k] = 1 + np.clip((comps[:, k] - lo) / (hi - lo + 1e-12), 0, 1) * 254
    out[~valid] = 0
    return out.reshape(h, w, 3)


def prepare_scene(img: np.ndarray, gt: np.ndarray | None, patch: int, root: Path, scene: str) -> dict:
    """Crop one scene to a patch multiple and write its files under ``root``; returns the tiling record."""
    crop = tiling.crop_box(img.shape[0], img.shape[1], patch)
    info = crop.to_dict()

    (root / "tiles").mkdir(parents=True, exist_ok=True)
    # Remove files an older version of this script left behind (<Scene>_t0.png, ...), so
    # infer.py doesn't find both the old pieces and the new single image.
    for old in (root / "tiles").glob(f"{scene}_t*.png"):
        old.unlink()
    Image.fromarray(crop.apply(img)).save(root / "tiles" / f"{scene}.png")

    if gt is not None:
        (root / "labels").mkdir(exist_ok=True)
        for old in (root / "labels").glob(f"{scene}_t*.npy"):
            old.unlink()
        np.save(root / "labels" / f"{scene}.npy", crop.apply(gt))   # same crop as the image
        info["labeled_px"] = int((gt > 0).sum())
        info["labeled_removed_px"] = int((gt > 0).sum() - (crop.apply(gt) > 0).sum())
    else:
        info["labeled_px"] = info["labeled_removed_px"] = 0

    (root / "tiling.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/hs_raw", help="folder with the raw .mat cubes and GT files")
    p.add_argument("--out", default="data/hs_bench", help="folder to write the prepared scenes into")
    p.add_argument("--patch-size", type=int, default=14,
                   help="DINOv2 patch size; every scene is cropped to a multiple of it")
    p.add_argument("--road-subset", default=None, metavar="TXT",
                   help="prepare the road-detection scenes listed in this file instead of SCENES "
                        "(--raw then holds <Scene>/<cube>.mat + <gt>.mat, as scripts/fetch_road_scenes.py "
                        "writes them)")
    args = p.parse_args()

    scenes = SCENES
    if args.road_subset:
        from eodino import roads
        scenes = {}
        for scene in roads.load_subset(args.road_subset):
            mats = sorted((Path(args.raw) / scene).glob("*.mat"))
            gts = [m for m in mats if "gt" in m.name.lower()]
            cubes = [m for m in mats if m not in gts]
            if len(gts) != 1 or len(cubes) != 1:
                raise SystemExit(f"{scene}: expected one cube and one GT .mat in {Path(args.raw) / scene}, "
                                 f"found {[m.name for m in mats]}")
            scenes[scene] = (f"{scene}/{cubes[0].name}", f"{scene}/{gts[0].name}")

    rows = []
    for scene, (cube_f, gt_f) in scenes.items():
        cube = pick(read_mat(Path(args.raw) / cube_f), 3, cube_f, prefer=("data",))
        gt = None
        if gt_f: # If it has a ground truth
            # using the base file path, append a /data to it. read_mat(path, 2, gt_file)
            gt = np.rint(pick(read_mat(Path(args.raw) / gt_f), 2, gt_f, prefer=("gt",))).astype(np.int64)
            cube = orient_cube(cube, gt.shape)              # band-first cubes -> (H, W, B)
        img = cube_to_pca_rgb(cube)
        if gt is not None:
            assert gt.shape == img.shape[:2], f"{scene}: GT {gt.shape} != cube {img.shape[:2]}"
        info = prepare_scene(img, gt, args.patch_size, Path(args.out) / scene, scene)
        rows.append((scene, info, "no GT" if gt is None else f"{len(np.unique(gt[gt > 0]))} classes"))

    # Summary table: how much of each scene the crop threw away.
    print(f"{'scene':12s} {'original':>11s} {'kept':>11s} {'grid':>9s} {'tiles':>6s} "
          f"{'removed px':>11s} {'%':>5s}  {'labeled px lost':>15s}  GT")
    for scene, i, gt_note in rows:
        print(f"{scene:12s} {i['original_shape'][0]:>5d}x{i['original_shape'][1]:<5d} "
              f"{i['kept_shape'][0]:>5d}x{i['kept_shape'][1]:<5d} "
              f"{i['grid'][0]:>4d}x{i['grid'][1]:<4d} {i['tiles']:>6d} "
              f"{i['removed_px']:>11,d} {i['removed_pct']:>5.1f}  {i['labeled_removed_px']:>15,d}  {gt_note}")


if __name__ == "__main__":
    main()
