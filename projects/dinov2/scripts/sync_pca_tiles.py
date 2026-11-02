"""
Pull the pre-tiled PCA dataset from ARL GovCloud S3 onto the run host's disk.

Dimensionality reduction happens in a separate body of code that publishes
already-tiled, DINOv2-ready PCA tiles to a prefix in the ARL bucket. This script
just mirrors that prefix to the machine that runs the DINOv2 work — normally an
**EC2 GPU instance** — skipping files already present so re-runs are cheap.

"Local dir" here means the run host's own filesystem (the EC2 instance's scratch
disk), NOT your personal laptop. Your laptop does not need to be on: run this on
the same EC2 instance where scripts/infer.py and scripts/pretrain_ssl.py run, so
DINOv2 reads tiles from fast local disk instead of an S3 GET per access.

Usage (on the EC2 run host):
  python scripts/sync_pca_tiles.py            # configured source
  python scripts/sync_pca_tiles.py \
      --s3-prefix s3://xmera-user-663684808208-us-gov-west-1-an/crh6108/pca_tiles \
      --local data/pca_tiles --list

Source / bucket / region / profile default to configs/aws.yaml (env-overridable);
no credentials are read here — boto3 resolves them from the standard chain.
"""
import argparse
import sys
from pathlib import Path

# Make `import eodino` work when this file is run directly (the package lives in ../src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import pca_dataset  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", default="data/pca_tiles",
                   help="dir on the run host (EC2 disk) to mirror into")
    p.add_argument("--s3-prefix", default=None, help="override the configured PCA source")
    p.add_argument("--list", action="store_true", help="list tile URIs and exit (no download)")
    return p.parse_args()


def main():
    args = parse_args()
    print(f"PCA source: {pca_dataset.source_uri()}")
    if args.list:                                # dry run: just show what is there
        uris = pca_dataset.list_tiles()
        for u in uris:
            print(u)
        print(f"{len(uris)} objects")
        return
    root = pca_dataset.sync(args.local, args.s3_prefix)
    print(f"Synced -> {root}")


if __name__ == "__main__":
    main()
