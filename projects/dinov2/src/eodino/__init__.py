"""
eodino — Earth-observation DINOv2.

Pipeline
--------
    ARL GovCloud S3 (pre-tiled, DINOv2-ready PCA tiles)
                     │  aws.sync_prefix
                     ▼
                PCA tiles ──┬─► variant 1: off-the-shelf inference
                            └─► variant 2: SSL pretrain (EC2) → inference

Dimensionality reduction (hyperspectral bands -> 3 channels) is done by a
SEPARATE body of code that publishes already-tiled, /14-divisible PCA tiles to a
prefix in the ARL bucket. This repo only *consumes* those tiles: both variants
read the SAME PCA dataset. Road detection is the downstream task, evaluated
qualitatively (no labels).

The only PCA left in this repo is the FEATURE PCA — DINOv2 patch embeddings -> 3
components, for road-structure visualization only (see feature_pca). It is NOT
the input dimensionality reduction, which lives elsewhere.
"""

__all__ = [
    "aws",          # cloud I/O: ARL GovCloud S3 (pull PCA tiles / push results)
    "pca_dataset",  # resolve + sync the pre-tiled PCA source prefix
    "dataset",      # torch Dataset over the PCA tiles
    "backbone",     # load DINOv2 ViT + extract patch features
    "feature_pca",  # FEATURE PCA + road/not-road qualitative panels
    "ssl_dataset",  # bridge PCA tiles into upstream DINOv2 SSL training
]
