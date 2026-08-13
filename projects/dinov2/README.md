# DINOv2 project

Training / fine-tuning experiments built on
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2),
vendored as a git submodule under `external/dinov2`.

## Layout
| Path | Purpose | Tracked in git? |
|------|---------|-----------------|
| `external/dinov2/` | Upstream DINOv2 (submodule, pinned commit) | yes (as submodule ref) |
| `configs/` | My training / fine-tune configs | yes |
| `scripts/` | My launch & data-prep scripts | yes |
| `src/` | My code (datasets, heads, eval) | yes |
| `notebooks/` | Exploration | yes |
| `data/` | Datasets | no (gitignored) |
| `checkpoints/` | Model weights I produce/download | no (gitignored) |
| `outputs/` | Logs, runs, results | no (gitignored) |

## Environment
Runs in the `hyper` conda env (Python 3.12). GPU: NVIDIA RTX PRO 1000
(Blackwell, 8 GB) — install a CUDA 12.8+ PyTorch build.

## Getting the submodule after a fresh clone
```bash
git submodule update --init --recursive
```
