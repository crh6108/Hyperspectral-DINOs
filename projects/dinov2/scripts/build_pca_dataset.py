"""
Stage 1 (EC2 ingest): AVIRIS-NG hyperspectral -> input-PCA tile dataset on ARL S3.

Downloads .hdr/.bin granule pairs from the ORNL DAAC, runs the global
StandardScaler + IncrementalPCA workflow, tiles each PCA scene at a 14-divisible
size, and uploads the tiles + PCA model + manifest to ARL GovCloud S3.

Prereqs:
  - Earthdata Login creds (~/.netrc or EARTHDATA_USERNAME/PASSWORD)
  - ARL creds for the GovCloud profile (EODINO_ARL_PROFILE or default chain)
  - enough local scratch disk for the granules (cubes can exceed 9 GB)

Example:
  conda run -n dinov2 python scripts/build_pca_dataset.py \
      --granules configs/granules_v1.txt \
      --out s3://xmera-user-663684808208-us-gov-west-1-an/crh6108/pca_tiles/v1 \
      --tile-size 518
"""
import argparse
import sys
from pathlib import Path

# make src/ importable when run from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import aws, pca_dataset  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--granules", required=True,
                   help="text file of s3:// AVIRIS .hdr/.bin URIs (one per line)")
    p.add_argument("--out", default=None,
                   help="ARL S3 destination prefix (default <arl_uri>/pca_tiles/v1)")
    p.add_argument("--scratch", default="data/aviris_scratch")
    p.add_argument("--local-out", default="data/pca_tiles")
    p.add_argument("--tile-size", type=int, default=518, help="must be divisible by 14")
    p.add_argument("--n-components", type=int, default=3)
    p.add_argument("--chunk-rows", type=int, default=300)
    p.add_argument("--no-incremental", action="store_true",
                   help="use one-shot PCA instead of IncrementalPCA (needs RAM)")
    p.add_argument("--no-upload", action="store_true", help="skip S3 upload (local only)")
    return p.parse_args()


def main():
    args = parse_args()
    uris = [ln.strip() for ln in Path(args.granules).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    cfg = pca_dataset.PcaConfig(
        n_components=args.n_components,
        chunk_rows=args.chunk_rows,
        tile_size=args.tile_size,
        incremental=not args.no_incremental,
    )
    manifest = pca_dataset.run(
        granule_uris=uris,
        out_prefix=args.out,
        scratch=args.scratch,
        local_out=args.local_out,
        cfg=cfg,
        aws_cfg=aws.AwsConfig.from_env(),
        upload_to_s3=not args.no_upload,
    )
    print(f"\nDone. {manifest['n_tiles']} tiles across {len(manifest['scenes'])} scene(s).")


if __name__ == "__main__":
    main()
