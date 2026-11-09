"""
Download the road-detection subset (configs/HS-SingleScene-RoadDet.txt) from S3.

  s3://<bucket>/crh6108/HS-SingleScene/<Scene>/<cube>.mat + <gt>.mat   ->   <out>/<Scene>/

File names are read from the bucket when it can be listed; without s3:ListBucket the
Hugging Face names (eodino.roads.KNOWN_FILES, then data.mat / gt.mat) are tried instead.
Scenes already on disk are skipped.

  python scripts/fetch_road_scenes.py --out data/hs_raw_road
  python scripts/fetch_road_scenes.py --class-of Pavia_center      # prints the road class id
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import aws, roads  # noqa: E402


def have(dest: Path) -> bool:
    mats = list(dest.glob("*.mat"))
    return any("gt" in m.name.lower() for m in mats) and any("gt" not in m.name.lower() for m in mats)


def fetch_scene(scene: str, dest: Path, cfg) -> str:
    """Download one scene; returns the S3 folder that worked. Raises if nothing could be fetched."""
    for folder in roads.folder_candidates(scene):
        base = cfg.uri(roads.S3_FOLDER, folder)
        try:                                                    # 1) real names, if the bucket can be listed
            names = [u for u in aws.list_uris(base + "/", cfg) if u.lower().endswith(".mat")]
        except Exception:                                       # no ListBucket: guess the names
            names = []
        if not names:
            pairs = [roads.KNOWN_FILES.get(roads.canonical(scene)), ("data.mat", "gt.mat")]
            names = [f"{base}/{f}" for p in pairs if p for f in p]
        got = 0
        for uri in names:
            try:
                aws.download(uri, dest / uri.rsplit("/", 1)[1], cfg)
                got += 1
            except Exception:
                (dest / uri.rsplit("/", 1)[1]).unlink(missing_ok=True)
        if have(dest):
            return folder
    raise RuntimeError(f"{scene}: no cube + GT found under {cfg.uri(roads.S3_FOLDER)}/ "
                       f"(tried folders {roads.folder_candidates(scene)})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", default=str(roads.SUBSET_FILE), help="the 'Scene (road class)' list")
    p.add_argument("--out", default="data/hs_raw_road", help="where the scene folders go")
    p.add_argument("--class-of", default=None, help="just print this scene's road class id and exit")
    args = p.parse_args()
    subset = roads.load_subset(args.subset)
    if args.class_of:
        print(subset[roads.canonical(args.class_of)])
        return
    cfg = aws.AwsConfig.from_env()
    failed = []
    for scene, road in subset.items():
        dest = Path(args.out) / scene
        if have(dest):
            print(f"{scene:18s} already in {dest}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        try:
            print(f"{scene:18s} road class {road:>2d}  <- {roads.S3_FOLDER}/{fetch_scene(scene, dest, cfg)}/")
        except Exception as e:
            print(f"{scene:18s} FAILED: {e}")
            failed.append(scene)
    if failed:
        raise SystemExit(f"not fetched: {failed}")


if __name__ == "__main__":
    main()
