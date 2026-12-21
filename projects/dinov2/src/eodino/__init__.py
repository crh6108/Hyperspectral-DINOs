"""
eodino — Earth-observation DINOv2.

Pipeline
--------
    ARL GovCloud S3 (or a local folder)  ── PCA images ──┐
                                                         ▼
    Track 1 (optional):  SSL pretraining on UNLABELED PCA tiles  ─► new weights
                                                         │
    Track 2:  frozen DINOv2 (Meta's weights, or Track 1's) ─► one embedding per patch, per scene
                ─► LEAVE ONE SCENE OUT over the 13 road benchmarks: train the road decoder
                   (patch tokens upsampled to pixels + the pixels' spectra) on 12 scenes
                ─► score it, per pixel, on the validation 13th ─► metrics.json / loss.png / workbook

A "tile" is one patch: the patch-size x patch-size square that DINOv2 turns into one
vector. Benchmark scenes are cropped (a few border rows/columns) to a whole number of
patches, never resized, and the pixels removed are reported.

The earlier supervised protocol (sklearn mlp / logreg / kmeans heads, a random train/test split of
the patches of each scene, k-fold CV over those patches) was retired; it lives in ``Old/``.

Dimensionality reduction (hyperspectral bands -> 3 channels) happens either in a
SEPARATE body of code that publishes PCA tiles to the ARL bucket, or, for the HS
benchmark scenes, in scripts/prepare_hs_benchmarks.py. Everything here *consumes* those
images. Ground-truth labels are used only to train and score the road decoder.

The only other PCA in this repo is the FEATURE PCA — DINOv2 patch embeddings -> 3
components, for pictures only (see feature_pca).
"""

__all__ = [
    "aws",          # cloud I/O: ARL GovCloud S3 (pull images / push results)
    "pca_dataset",  # resolve + sync the PCA tile source prefix
    "tiling",       # crop to whole patches
    "dataset",      # torch Dataset over the PCA tiles (native size, cropped)
    "backbone",     # load DINOv2 ViT + extract patch features
    "feature_pca",  # FEATURE PCA + KMeans picture panels
    "metrics",      # fold scoring (OA / AA / P / R / F1), reports, the training-loss plot
    "road_decoder", # the --head road decoder + leave-one-scene-out
    "roads",        # the road subset file, binary road masks
    "ssl_dataset",  # bridge PCA tiles into upstream DINOv2 SSL training
]
