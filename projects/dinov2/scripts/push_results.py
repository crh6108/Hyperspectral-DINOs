"""
Push inference results (outputs/) back to ARL GovCloud S3.

The EC2 run host's disk is scratch -- panels written by scripts/infer.py vanish
when the instance is torn down. This mirrors a local results folder up to the
workspace prefix (``EODINO_ARL_PREFIX``, default ``crh6108/``) so they persist.

Usage (on the EC2 run host):
  python scripts/push_results.py --local outputs/offtheshelf
  # -> s3://<bucket>/crh6108/results/offtheshelf/<files>

  # results only -- leave the big weight file out (push it separately to weights/)
  python scripts/push_results.py --local outputs/myrun --exclude "*.pth"

  # preview what would be uploaded, without uploading anything
  python scripts/push_results.py --local outputs/offtheshelf --list

Bucket / prefix / region / profile default to configs/aws.yaml (env-overridable);
no credentials are read here -- boto3 resolves them from the standard chain.
"""
import argparse
import sys
from pathlib import Path

# Make `import eodino` work when this file is run directly (the package lives in ../src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import aws  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--local", required=True, help="local results folder on the run host")
    p.add_argument("--dest", default=None,
                   help="key suffix under the workspace prefix "
                        "(default: results/<local folder name>)")
    p.add_argument("--pattern", default="*", help="only upload files matching this glob (default: all)")
    p.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                   help="skip files whose name matches this glob, e.g. '*.pth' (repeatable)")
    p.add_argument("--list", action="store_true", help="print target URI + files, don't upload")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = aws.AwsConfig.from_env()                        # bucket / prefix / region from env vars
    local = Path(args.local)
    if not local.is_dir():
        raise SystemExit(f"not a directory: {local}")

    dest = args.dest or f"results/{local.name}"
    target = cfg.uri(dest)                                # s3://bucket/<prefix>/<dest>
    exclude = tuple(args.exclude)
    files = aws.files_to_push(local, args.pattern, exclude)   # the same list upload_dir will send
    print(f"{len(files)} file(s) under {local}  ->  {target}")

    if args.list:                                         # dry run: show, don't upload
        for p in files:
            print(f"  {p.relative_to(local).as_posix()}")
        return

    n = aws.upload_dir(local, target, cfg, pattern=args.pattern, exclude=exclude)
    print(f"Pushed {n} file(s) -> {target}")


if __name__ == "__main__":
    main()
