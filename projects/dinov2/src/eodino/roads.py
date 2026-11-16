"""
roads -- the road-detection subset of the HS benchmark and the binary road masks.

Used by ``--head road``:
  * :func:`parse_subset` reads ``configs/HS-SingleScene-RoadDet.txt`` (``Scene (road class id)``);
  * :func:`folder_candidates` / :data:`KNOWN_FILES` say where a scene's files live in S3
    (``HS-Benchmarks/<Scene>/``, laid out like the Hugging Face repo Tanishq165/HSI_Datasets);
  * :func:`road_masks` / :func:`save_road_masks` turn the head's per-patch predictions into a
    binary road mask and draw it next to the ground-truth road mask.

Pure numpy + PIL, so it is testable without torch or sklearn.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

SUBSET_FILE = Path(__file__).resolve().parents[2] / "configs" / "HS-SingleScene-RoadDet.txt"
# Where the full benchmark cubes + GT live: s3://<bucket>/<prefix>/HS-Benchmarks/<Scene>/<cube>.mat + <gt>.mat.
# (HS-SingleScene/ holds only 7 older flat files with reduced 7-class Houston labels; HS-RoadDet/ is empty.)
S3_FOLDER = "HS-Benchmarks"

# Scene folder -> (cube file, GT file), as named in the Hugging Face repo. Used only when the
# bucket cannot be listed (no s3:ListBucket); otherwise the real file names are read from S3.
KNOWN_FILES = {
    "Chikusei": ("Chikusei_data.mat", "Chikusei_gt.mat"),
    "Houston13": ("houston13_data.mat", "houston13_gt.mat"),
    "Houston18": ("Houston_data.mat", "Houston_gt.mat"),
    "Muufl": ("muufl_data.mat", "muufl_gt.mat"),
    "Pavia_Center": ("PaviaC_data.mat", "PaviaC_gt.mat"),
    "Pavia_University": ("PaviaU_data.mat", "PaviaU_gt.mat"),
    "Pingan": ("pingan_data.mat", "pingan_gt.mat"),
    "Qingyun": ("qingyun_data.mat", "qingyun_gt.mat"),
    "Tangdoaowan": ("tangdaowan_data.mat", "tangdaowan_gt.mat"),
    "Trento": ("Trento_data.mat", "Trento_gt.mat"),
    "WHU-Hi-HanChuan": ("WHU_Hi_HanChuan_data.mat", "WHU_Hi_HanChuan_gt.mat"),
    "WHU-Hi-HongHu": ("WHU_Hi_HongHu_data.mat", "WHU_Hi_HongHu_gt.mat"),
    "WHU-Hi-LongKou": ("WHU_Hi_LongKou_data.mat", "WHU_Hi_LongKou_gt.mat"),
}
_LINE = re.compile(r"^\s*([^#(]+?)\s*\(\s*(\d+)\s*\)\s*$")


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", name).lower()


_CANON = {_norm(k): k for k in KNOWN_FILES}


def canonical(name: str) -> str:
    """'Pavia_center' -> 'Pavia_Center' (the repo's folder name); unknown names pass through."""
    return _CANON.get(_norm(name), name.strip().replace(" ", "_"))

# parse_subset is the function that grabs the road class number from each file
def parse_subset(text: str) -> dict[str, int]:
    """``{scene: road class id}`` from the subset file. Lines without ``(n)`` and ``#`` comments are skipped."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            out[canonical(m.group(1))] = int(m.group(2))
    if not out:
        raise ValueError("no 'Scene (road class id)' lines found")
    return out


def load_subset(path: str | Path = SUBSET_FILE) -> dict[str, int]:
    return parse_subset(Path(path).read_text(encoding="utf-8"))


def folder_candidates(scene: str) -> list[str]:
    """Folder spellings to try under ``HS-Benchmarks/`` (the bucket has 'Pavia Center'; the Hugging Face README says 'Pavia_Center')."""
    c = canonical(scene)
    return list(dict.fromkeys([c, c.replace("_", " ")]))


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
def road_masks(pred_tiles: np.ndarray, grid: tuple[int, int], patch: int,
               gt: np.ndarray, road_class: int) -> dict[str, np.ndarray]:
    """Pixel-resolution road masks for one cropped scene.

    ``pred_tiles``: ``(gh*gw,)`` predicted class id per patch, ``-1`` where the patch was not
    scored (never in a test fold, or unlabeled). ``gt``: the cropped ``(H, W)`` label raster.
    Returns bool ``(H, W)`` arrays: ``pred`` (predicted road), ``gt`` (true road) and
    ``scored`` (pixels belonging to a patch the head predicted).
    """
    gh, gw = grid
    if pred_tiles.shape != (gh * gw,) or gt.shape != (gh * patch, gw * patch):
        raise ValueError(f"{pred_tiles.shape} predictions / {gt.shape} labels do not fit a {gh}x{gw} grid of {patch}px patches")
    up = lambda a: np.repeat(np.repeat(a.reshape(gh, gw), patch, axis=0), patch, axis=1)  # noqa: E731
    return {"pred": up(pred_tiles == road_class), "gt": gt == road_class, "scored": up(pred_tiles >= 0)}


def pixel_road_masks(pred_px: np.ndarray, scored_px: np.ndarray, gt: np.ndarray,
                     road_class: int) -> dict[str, np.ndarray]:
    """Road masks from a per-PIXEL prediction (the ``--head road`` decoder): same keys as :func:`road_masks`.

    ``pred_px``: ``(H, W)`` ``1`` road / ``0`` not road, ``-1`` where the pixel was never predicted
    (outside every test patch). ``scored_px``: ``(H, W)`` bool, the labeled test pixels the metrics
    count. ``scored`` here is every PREDICTED pixel (not only labeled ones), so the picture shows the
    decoder's full output; the grey "unscored" colour then only marks pixels it never predicted.
    """
    if not (pred_px.shape == scored_px.shape == gt.shape):
        raise ValueError(f"{pred_px.shape} predictions / {scored_px.shape} scored / {gt.shape} labels differ")
    return {"pred": pred_px == 1, "gt": gt == road_class, "scored": pred_px >= 0}


# compare-image colours (RGB)
_C = {"tp": (46, 160, 67), "fp": (215, 58, 73), "fn": (31, 111, 235), "bg": (255, 255, 255), "unscored": (200, 200, 200)}


def save_road_masks(masks: dict[str, np.ndarray], out_dir: str | Path, road_class: int) -> dict[str, Path]:
    """Write ``road_pred.png`` / ``road_gt.png`` (0/255 binary), ``road_pred.npy`` and ``road_compare.png``.

    The compare picture shows, among scored pixels: green = road in both, red = predicted road
    that is not road in the ground truth, blue = real road that was missed. Grey = pixels in
    patches that were not scored; white = everything else.
    """
    from PIL import Image
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred, gt, scored = masks["pred"], masks["gt"], masks["scored"]
    paths = {"pred": out / "road_pred.png", "gt": out / "road_gt.png",
             "compare": out / "road_compare.png", "pred_npy": out / "road_pred.npy"}
    Image.fromarray(pred.astype(np.uint8) * 255).save(paths["pred"])
    Image.fromarray(gt.astype(np.uint8) * 255).save(paths["gt"])
    np.save(paths["pred_npy"], pred)
    img = np.empty(pred.shape + (3,), dtype=np.uint8)
    img[:] = _C["bg"]
    img[~scored] = _C["unscored"]
    img[scored & pred & gt] = _C["tp"]
    img[scored & pred & ~gt] = _C["fp"]
    img[scored & ~pred & gt] = _C["fn"]
    img[~scored & gt] = (150, 170, 215)          # real road in patches that were not scored
    Image.fromarray(img).save(paths["compare"])
    return paths
