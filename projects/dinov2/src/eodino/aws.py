"""
aws — cloud I/O for the eodino pipeline (ARL GovCloud S3).

Dimensionality reduction now lives in a separate body of code. This repo only
*consumes* the already-processed, pre-tiled PCA data and (optionally) writes
results back. Everything lives in one GovCloud bucket:

  ``s3://xmera-user-663684808208-us-gov-west-1-an/crh6108/``  (us-gov-west-1)

with the PCA tiles under their own prefix (``EODINO_PCA_PREFIX``). boto3 resolves
the aws-us-gov partition automatically from the region.

Nothing here hardcodes a credential. Bucket / prefix / region / profile come from
the environment (see ``configs/aws.yaml``), falling back to the known defaults
below. boto3 is imported lazily so the pure-array code stays testable without it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

# Known ARL GovCloud location (env-overridable).
ARL_BUCKET_DEFAULT = "xmera-user-663684808208-us-gov-west-1-an"
ARL_PREFIX_DEFAULT = "crh6108/"
ARL_REGION_DEFAULT = "us-gov-west-1"
# The pre-tiled PCA dataset lives under this key prefix in the same bucket.
PCA_PREFIX_DEFAULT = "crh6108/pca_tiles/"


# --------------------------------------------------------------------------- #
# Config (names/locations only — never secrets)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AwsConfig:
    bucket: str = ARL_BUCKET_DEFAULT
    prefix: str = ARL_PREFIX_DEFAULT       # results / general workspace prefix
    pca_prefix: str = PCA_PREFIX_DEFAULT   # source of pre-tiled PCA tiles
    region: str = ARL_REGION_DEFAULT
    profile: Optional[str] = None          # boto3 named profile; None -> default chain

    @classmethod
    def from_env(cls) -> "AwsConfig":
        return cls(
            bucket=os.environ.get("EODINO_ARL_BUCKET", ARL_BUCKET_DEFAULT),
            prefix=os.environ.get("EODINO_ARL_PREFIX", ARL_PREFIX_DEFAULT),
            pca_prefix=os.environ.get("EODINO_PCA_PREFIX", PCA_PREFIX_DEFAULT),
            region=os.environ.get("EODINO_ARL_REGION", ARL_REGION_DEFAULT),
            profile=os.environ.get("EODINO_ARL_PROFILE") or None,
        )

    def uri(self, *parts: str) -> str:
        """``s3://bucket/prefix/...`` under the general workspace prefix."""
        key = "/".join(p.strip("/") for p in (self.prefix, *parts) if p)
        return f"s3://{self.bucket}/{key}"

    def pca_uri(self, *parts: str) -> str:
        """``s3://bucket/pca_prefix/...`` — the pre-tiled PCA source."""
        key = "/".join(p.strip("/") for p in (self.pca_prefix, *parts) if p)
        return f"s3://{self.bucket}/{key}"


def _split_s3_uri(uri: str) -> tuple[str, str]:
    assert uri.startswith("s3://"), f"not an s3 uri: {uri}"
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key


# --------------------------------------------------------------------------- #
# S3 helpers
# --------------------------------------------------------------------------- #
def session(cfg: Optional[AwsConfig] = None):
    """boto3 Session (named profile or default cred chain).

    Region ``us-gov-west-1`` makes botocore resolve the ``aws-us-gov`` partition
    endpoints automatically — no special client config needed.
    """
    import boto3  # lazy

    cfg = cfg or AwsConfig.from_env()
    return boto3.Session(profile_name=cfg.profile, region_name=cfg.region)


def s3(cfg: Optional[AwsConfig] = None):
    """boto3 S3 client for the ARL GovCloud account."""
    return session(cfg).client("s3")


def upload(local_path: str | os.PathLike, s3_uri: str, cfg: Optional[AwsConfig] = None) -> None:
    """Upload a local file to ``s3://bucket/key``."""
    bucket, key = _split_s3_uri(s3_uri)
    s3(cfg).upload_file(str(local_path), bucket, key)


def download(s3_uri: str, local_path: str | os.PathLike, cfg: Optional[AwsConfig] = None) -> Path:
    """Download ``s3://bucket/key`` to ``local_path``."""
    bucket, key = _split_s3_uri(s3_uri)
    dest = Path(local_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3(cfg).download_file(bucket, key, str(dest))
    return dest


def list_uris(s3_prefix_uri: str, cfg: Optional[AwsConfig] = None) -> Iterator[str]:
    """Yield every ``s3://`` object URI under a prefix."""
    bucket, prefix = _split_s3_uri(s3_prefix_uri)
    paginator = s3(cfg).get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield f"s3://{bucket}/{obj['Key']}"


def sync_prefix(s3_prefix_uri: str, local_dir: str | os.PathLike, cfg: Optional[AwsConfig] = None) -> Path:
    """Mirror every object under a prefix into ``local_dir`` (skips existing).

    Used to pull the pre-tiled PCA dataset once, then read from local disk.
    """
    bucket, prefix = _split_s3_uri(s3_prefix_uri)
    root = Path(local_dir)
    for uri in list_uris(s3_prefix_uri, cfg):
        rel = _split_s3_uri(uri)[1][len(prefix):].lstrip("/")
        if not rel:
            continue
        dest = root / rel
        if not dest.exists():
            download(uri, dest, cfg)
    return root


def upload_dir(
    local_dir: str | os.PathLike,
    s3_prefix_uri: str,
    cfg: Optional[AwsConfig] = None,
    pattern: str = "*",
) -> int:
    """Upload every file under ``local_dir`` to ``s3_prefix_uri`` (recursive).

    Preserves the tree beneath ``local_dir`` as the key suffix. Returns the count
    uploaded. Used to push inference results (``outputs/``) back to the workspace
    prefix so they survive EC2 teardown.
    """
    root = Path(local_dir)
    base = s3_prefix_uri.rstrip("/")
    n = 0
    for path in sorted(root.rglob(pattern)):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        upload(path, f"{base}/{rel}", cfg)
        n += 1
    return n