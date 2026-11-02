"""
pca_dataset — the PCA tile *source*.

Dimensionality reduction (hyperspectral -> 3 channels) is done by a separate body
of code and its output — already tiled, DINOv2-ready PCA tiles — is published to a
prefix in the ARL GovCloud bucket. This module just resolves that S3 source and
mirrors it to local disk; inference and SSL pretraining then read the local tiles via
:class:`eodino.dataset.PCATileDataset`. (Running fully locally? Skip this module and
point ``--data`` at a folder that already has the tiles.)

    ARL S3  s3://<bucket>/<pca_prefix>/  ──sync──►  local tiles ──► DINOv2

There is NO input-PCA computation here anymore. The only PCA left in the repo is
the FEATURE PCA (DINOv2 embeddings -> 3 comps for visualization) in
:mod:`eodino.feature_pca`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import aws


def source_uri(cfg: Optional[aws.AwsConfig] = None) -> str:
    """The ``s3://bucket/pca_prefix/`` where the pre-tiled PCA tiles live."""
    cfg = cfg or aws.AwsConfig.from_env()      # bucket/prefix come from EODINO_* env vars
    return cfg.pca_uri()


def sync(
    local_dir: str | Path = "data/pca_tiles",
    s3_prefix: Optional[str] = None,
    cfg: Optional[aws.AwsConfig] = None,
) -> Path:
    """Mirror the PCA tiles from S3 into ``local_dir`` (skips files already present).

    Returns the local directory. Pass ``s3_prefix`` to override the configured
    source (e.g. a different dataset version).
    """
    cfg = cfg or aws.AwsConfig.from_env()
    return aws.sync_prefix(s3_prefix or source_uri(cfg), local_dir, cfg)


def list_tiles(cfg: Optional[aws.AwsConfig] = None) -> list[str]:
    """List the tile object URIs under the PCA source prefix (no download)."""
    cfg = cfg or aws.AwsConfig.from_env()
    return list(aws.list_uris(source_uri(cfg), cfg))
