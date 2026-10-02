"""
Turn the raw HS benchmark cubes in s3://.../crh6108/HS-SingleScene/ into the
3-channel PCA tiles + matching GT crops that scripts/infer.py consumes.

Per scene:  cube (H,W,B) -> PCA to 3 comps -> per-channel 2-98 pct stretch to
uint8 [1,255] (0 is reserved for background, i.e. all-zero spectra) -> cut into
near-square tiles along the long axis. Writes

  <out>/<Scene>/tiles/<Scene>_t<i>.png     3-channel PCA tile
  <out>/<Scene>/labels/<Scene>_t<i>.npy    GT crop (0 = unlabeled) -- omitted if no GT

Label files share the tile stem, which is what ``infer.py --labels <dir>`` matches on.

  python scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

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


def pick(arrs: dict[str, np.ndarray], ndim: int, what: str) -> np.ndarray:
    c = [v for v in arrs.values() if v.ndim == ndim]
    if len(c) != 1:
        raise ValueError(f"{what}: expected one {ndim}-D array, found {[v.shape for v in arrs.values()]}")
    return c[0]


def cube_to_pca_rgb(cube: np.ndarray) -> np.ndarray:
    """(H,W,B) -> (H,W,3) uint8 in [1,255]; all-zero spectra -> 0 (background)."""
    h, w, b = cube.shape
    x = np.nan_to_num(cube.reshape(-1, b).astype(np.float32))
    valid = (x != 0).any(axis=1)
    fit = x[valid]
    mean = fit.mean(axis=0)
    cov = (fit - mean).T @ (fit - mean) / max(len(fit) - 1, 1)
    _, vecs = np.linalg.eigh(cov)                     # ascending eigenvalues
    comps = (x - mean) @ vecs[:, ::-1][:, :3]
    out = np.zeros((h * w, 3), dtype=np.uint8)
    for k in range(3):
        lo, hi = np.percentile(comps[valid, k], [2, 98])
        out[:, k] = 1 + np.clip((comps[:, k] - lo) / (hi - lo + 1e-12), 0, 1) * 254
    out[~valid] = 0
    return out.reshape(h, w, 3)


def tile_slices(h: int, w: int):
    """Near-square tiles: split the long axis into round(long/short) equal parts."""
    n = max(1, round(max(h, w) / min(h, w)))
    axis = 0 if h >= w else 1
    edges = np.linspace(0, (h, w)[axis], n + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        yield (slice(a, b), slice(None)) if axis == 0 else (slice(None), slice(a, b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="data/hs_raw")
    p.add_argument("--out", default="data/hs_bench")
    args = p.parse_args()

    for scene, (cube_f, gt_f) in SCENES.items():
        cube = pick(read_mat(Path(args.raw) / cube_f), 3, cube_f)
        img = cube_to_pca_rgb(cube)
        gt = None
        if gt_f:
            gt = np.rint(pick(read_mat(Path(args.raw) / gt_f), 2, gt_f)).astype(np.int64)
            assert gt.shape == img.shape[:2], f"{scene}: GT {gt.shape} != cube {img.shape[:2]}"
        root = Path(args.out) / scene
        (root / "tiles").mkdir(parents=True, exist_ok=True)
        n = 0
        for i, sl in enumerate(tile_slices(*img.shape[:2])):
            Image.fromarray(img[sl]).save(root / "tiles" / f"{scene}_t{i}.png")
            if gt is not None:
                (root / "labels").mkdir(exist_ok=True)
                np.save(root / "labels" / f"{scene}_t{i}.npy", gt[sl])
            n += 1
        cls = f"{len(np.unique(gt[gt > 0]))} classes" if gt is not None else "no GT"
        print(f"{scene:12s} cube {cube.shape} -> {n} tile(s), {cls}")


if __name__ == "__main__":
    main()
