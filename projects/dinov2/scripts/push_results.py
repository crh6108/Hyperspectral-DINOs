"""
Push inference results (outputs/) back to ARL GovCloud S3.

The EC2 run host's disk is scratch — panels written by scripts/infer.py vanish
when the instance is torn down. This mirrors a local results dir up to the
workspace prefix (``EODINO_ARL_PREFIX``, default ``crh6108/``) so they persist.

Usage (on the EC2 run host):
  conda run -n dinov2 python scripts/push_results.py --local outputs/offtheshelf
  # -> s3://<bucket>/crh6108/results/offtheshelf/<files>

  conda run -n dinov2 python scripts/push_results.py \
      --local outputs/offtheshelf --dest results/offtheshelf --list

Bucket / prefix / region / profile default to configs/aws.yaml (env-overridable);
no credentials are read here — boto3 resolves them from the standard chain.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import aws  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", required=True, help="local results dir on the run host")
    p.add_argument("--dest", default=None,
                   help="key suffix under the workspace prefix "
                        "(default: results/<local dir name>)")
    p.add_argument("--pattern", default="*", help="glob filter within --local (default: all files)")
    p.add_argument("--list", action="store_true", help="print target URI + files, don't upload")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = aws.AwsConfig.from_env()
    local = Path(args.local)
    if not local.is_dir():
        raise SystemExit(f"not a directory: {local}")

    dest = args.dest or f"results/{local.name}"
    target = cfg.uri(dest)                      # s3://bucket/<prefix>/<dest>
    files = [p for p in sorted(local.rglob(args.pattern)) if p.is_file()]
    print(f"{len(files)} file(s) under {local}  ->  {target}")

    if args.list:
        for p in files:
            print(f"  {p.relative_to(local).as_posix()}")
        return

    n = aws.upload_dir(local, target, cfg, pattern=args.pattern)
    print(f"Pushed {n} file(s) -> {target}")


if __name__ == "__main__":
    main()
