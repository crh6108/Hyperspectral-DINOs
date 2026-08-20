"""
aws — cloud I/O for the eodino pipeline.

Two independent S3 worlds, deliberately kept separate:

  - EARTHDATA (read)  : NASA AVIRIS-NG L2 Reflectance granules, hosted by the
                        **ORNL DAAC** (bucket ``ornl-cumulus-prod-protected``,
                        us-west-2, aws commercial partition). Access is via
                        Earthdata Login, which mints *temporary* S3 credentials
                        scoped to the DAAC's bucket. Reached cross-partition from
                        our GovCloud host over HTTPS.
                        Use ``earthdata_fs()`` / ``download_earthdata()``.
  - ARL      (write)  : our GovCloud bucket where the PCA-tile dataset lands —
                        ``s3://xmera-user-663684808208-us-gov-west-1-an/crh6108/``
                        in ``us-gov-west-1``. Ordinary boto3 (the us-gov-west-1
                        region resolves the aws-us-gov partition automatically)
                        with an ``ARL_*`` profile / env credentials.

Nothing here hardcodes a credential. Every bucket / prefix / region / profile /
DAAC name is read from the environment (see ``configs/aws.yaml`` for the names),
falling back to the known defaults below, so the same code runs on a laptop, on
the ingest EC2 box, and in CI.

boto3 / earthaccess are heavy, cloud-only deps and are imported lazily inside the
functions that need them, so the pure-numpy code (PCA, tiling, feature-PCA) can
be unit-tested without them installed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

# Known ARL GovCloud destination (env-overridable).
ARL_BUCKET_DEFAULT = "xmera-user-663684808208-us-gov-west-1-an"
ARL_PREFIX_DEFAULT = "crh6108/"
ARL_REGION_DEFAULT = "us-gov-west-1"


# --------------------------------------------------------------------------- #
# Config (names/locations only — never secrets)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AwsConfig:
    # Earthdata / ORNL DAAC (read side; NASA commercial-partition bucket)
    earthdata_daac: str = "ORNL_CLOUD"      # earthaccess provider for AVIRIS-NG L2
    earthdata_region: str = "us-west-2"
    # ARL GovCloud (write side)
    arl_bucket: str = ARL_BUCKET_DEFAULT
    arl_prefix: str = ARL_PREFIX_DEFAULT
    arl_region: str = ARL_REGION_DEFAULT
    arl_profile: Optional[str] = None       # boto3 named profile; None -> default chain

    @classmethod
    def from_env(cls) -> "AwsConfig":
        return cls(
            earthdata_daac=os.environ.get("EODINO_EARTHDATA_DAAC", "ORNL_CLOUD"),
            earthdata_region=os.environ.get("EODINO_EARTHDATA_REGION", "us-west-2"),
            arl_bucket=os.environ.get("EODINO_ARL_BUCKET", ARL_BUCKET_DEFAULT),
            arl_prefix=os.environ.get("EODINO_ARL_PREFIX", ARL_PREFIX_DEFAULT),
            arl_region=os.environ.get("EODINO_ARL_REGION", ARL_REGION_DEFAULT),
            arl_profile=os.environ.get("EODINO_ARL_PROFILE") or None,
        )

    def arl_uri(self, *parts: str) -> str:
        """Build an ``s3://bucket/prefix/...`` URI under the ARL destination."""
        key = "/".join(p.strip("/") for p in (self.arl_prefix, *parts) if p)
        return f"s3://{self.arl_bucket}/{key}"


def _split_s3_uri(uri: str) -> tuple[str, str]:
    assert uri.startswith("s3://"), f"not an s3 uri: {uri}"
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key


# --------------------------------------------------------------------------- #
# Earthdata / ORNL DAAC (read side)
# --------------------------------------------------------------------------- #
def earthdata_login():
    """Authenticate to NASA Earthdata Login.

    Credentials come from (in order) a ``~/.netrc`` entry for
    ``urs.earthdata.nasa.gov``, or the ``EARTHDATA_USERNAME`` /
    ``EARTHDATA_PASSWORD`` env vars. Returns the ``earthaccess`` auth object.
    """
    import earthaccess  # lazy

    strategy = "environment" if os.environ.get("EARTHDATA_USERNAME") else "netrc"
    return earthaccess.login(strategy=strategy, persist=True)


def earthdata_fs(cfg: Optional[AwsConfig] = None):
    """fsspec S3 filesystem carrying temporary ORNL-DAAC S3 credentials."""
    import earthaccess  # lazy

    cfg = cfg or AwsConfig.from_env()
    earthdata_login()
    return earthaccess.get_s3_filesystem(provider=cfg.earthdata_daac)


def download_earthdata(
    s3_uris: list[str],
    local_dir: str | os.PathLike,
    cfg: Optional[AwsConfig] = None,
) -> list[Path]:
    """Download AVIRIS granule objects (``s3://ornl-cumulus-.../*.hdr|*.bin``) to disk.

    ENVI needs the ``.hdr`` + ``.bin`` pair on a local filesystem for memmap, so
    the ingest step pulls them to scratch before PCA. Returns local paths.
    """
    fs = earthdata_fs(cfg)
    root = Path(local_dir)
    root.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for uri in s3_uris:
        dest = root / Path(_split_s3_uri(uri)[1]).name
        if not dest.exists():
            fs.get(uri, str(dest))
        out.append(dest)
    return out


def search_granules(short_name: str, **kwargs) -> list:
    """Thin wrapper over ``earthaccess.search_data`` (bbox, temporal, count, ...)."""
    import earthaccess  # lazy

    earthdata_login()
    return earthaccess.search_data(short_name=short_name, **kwargs)


# --------------------------------------------------------------------------- #
# ARL GovCloud (write side)
# --------------------------------------------------------------------------- #
def arl_session(cfg: Optional[AwsConfig] = None):
    """boto3 Session for the ARL account (named profile or default cred chain).

    Region ``us-gov-west-1`` makes botocore resolve the ``aws-us-gov`` partition
    endpoints automatically — no special client config needed.
    """
    import boto3  # lazy

    cfg = cfg or AwsConfig.from_env()
    return boto3.Session(profile_name=cfg.arl_profile, region_name=cfg.arl_region)


def arl_s3(cfg: Optional[AwsConfig] = None):
    """boto3 S3 client for the ARL GovCloud account."""
    return arl_session(cfg).client("s3")


def upload(local_path: str | os.PathLike, s3_uri: str, cfg: Optional[AwsConfig] = None) -> None:
    """Upload a local file to ``s3://bucket/key`` in the ARL account."""
    bucket, key = _split_s3_uri(s3_uri)
    arl_s3(cfg).upload_file(str(local_path), bucket, key)


def download(s3_uri: str, local_path: str | os.PathLike, cfg: Optional[AwsConfig] = None) -> Path:
    """Download ``s3://bucket/key`` from the ARL account to ``local_path``."""
    bucket, key = _split_s3_uri(s3_uri)
    dest = Path(local_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arl_s3(cfg).download_file(bucket, key, str(dest))
    return dest


def list_uris(s3_prefix_uri: str, cfg: Optional[AwsConfig] = None) -> Iterator[str]:
    """Yield every ``s3://`` object URI under an ARL prefix."""
    bucket, prefix = _split_s3_uri(s3_prefix_uri)
    paginator = arl_s3(cfg).get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield f"s3://{bucket}/{obj['Key']}"


def sync_prefix(s3_prefix_uri: str, local_dir: str | os.PathLike, cfg: Optional[AwsConfig] = None) -> Path:
    """Mirror every object under an ARL prefix into ``local_dir``.

    The training / inference host pulls the PCA-tile dataset once, then reads it
    from local disk (see :class:`eodino.dataset.PCATileDataset`).
    """
    bucket, prefix = _split_s3_uri(s3_prefix_uri)
    root = Path(local_dir)
    for uri in list_uris(s3_prefix_uri, cfg):
        rel = _split_s3_uri(uri)[1][len(prefix):].lstrip("/")
        if rel:
            download(uri, root / rel, cfg)
    return root
