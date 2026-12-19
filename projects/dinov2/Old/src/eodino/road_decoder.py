"""
road_decoder -- the pixel-level road head used by ``scripts/infer.py --head road``.

The frozen DINOv2 backbone gives ONE embedding per patch ("tile"). Road detection needs a
decision per PIXEL, so this module trains a small upsampling segmentation decoder on top of
those tile embeddings, and fuses the pixel's own spectral values back in on the way up:

    DINO tokens (C, gh, gw) ──1x1 conv──► (W, gh, gw)                      spatial CONTEXT
        │  upsample x f1 ─┐                                                  (one vector per patch)
        │  + spectral skip: the image average-pooled to this resolution, 1x1 conv   <- SPECTRAL
        │  3x3 conv        │      one stage per prime factor f of the patch size
        │  upsample x f2 ─┘      (patch 14 = 2 x 7: gh x gw -> 2gh x 2gw -> H x W)
        ▼
    (W', H, W)  ── concat ──  per-pixel spectral features (1x1 conv of the raw pixel)
        ▼
    FUSED pixel features (W' + S, H, W)
        ▼
    MLP(2): 1x1 conv -> 2 hidden units -> LeakyReLU -> 1x1 conv -> 1 road logit  (per pixel)

"Spectral" here means the pixel values of the image given to ``--data``: the 3-channel PCA of
the hyperspectral cube (the same pixels DINOv2 sees). Nothing else of the cube reaches infer.py.

Training and scoring keep the project's protocol: the patches are split into train / test (or
CV folds) exactly as for the other heads (:func:`eodino.tiling.make_folds`). The decoder is fitted
on the labeled PIXELS of the train patches only and scored on the labeled pixels of the test
patches, as a binary problem (road vs. labeled not-road). Unlabeled pixels (GT 0) are ignored.
The backbone is never changed; only this decoder is trained, from scratch, once per fold.

Inference is fully convolutional with fixed (eval-mode) BatchNorm statistics, so a scene can be
decoded in bands of patch rows with a small halo and give the same answer as one big pass.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import metrics

# The decoder's convolutions and bilinear upsamples reach at most ~2.1 patches from a pixel
# (14 px token interpolation + 7 + 7 + 1 for patch 14); 3 patches of halo is always enough.
HALO = 3


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def upsample_factors(patch: int) -> list[int]:
    """Prime factors of the patch size, smallest first: 14 -> [2, 7], 7 -> [7], 2 -> [2], 1 -> []."""
    out, n, f = [], int(patch), 2
    while n > 1:
        while n % f == 0:
            out.append(f)
            n //= f
        f += 1
    return out


def _conv_bn_relu(c_in: int, c_out: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class RoadDecoder(nn.Module):
    """Tile embeddings + pixel values -> one road logit per pixel (see the module docstring)."""

    def __init__(self, in_dim: int, patch: int, spectral_ch: int = 3, width: int = 64,
                 spec_width: int = 16, hidden: int = 2):
        super().__init__()
        self.patch, self.factors = int(patch), upsample_factors(patch)
        self.reduce = _conv_bn_relu(in_dim, width, 1)            # shrink the C-dim DINO token
        self.cells, self.stages, self.skips = [], nn.ModuleList(), nn.ModuleList()
        ch, cell = width, self.patch                             # `cell` = pixels per feature-map cell
        for i, f in enumerate(self.factors):
            cell //= f
            out = max(width // 2 ** (i + 1), 16)
            has_skip = cell > 1                                  # the last stage (1 px) is fused below
            self.cells.append(cell)
            self.skips.append(_conv_bn_relu(spectral_ch, spec_width, 1) if has_skip else nn.Identity())
            self.stages.append(_conv_bn_relu(ch + (spec_width if has_skip else 0), out, 3))
            ch = out
        self.pixel_spec = _conv_bn_relu(spectral_ch, spec_width, 1)   # per-pixel spectral features
        # The per-pixel MLP(2). LeakyReLU, not ReLU: with only 2 hidden units a unit that dies early
        # leaves one unit (or none) to separate the classes, and training collapsed to "all road" /
        # "all not-road" for 2 of 8 seeds on the synthetic test scene. LeakyReLU fixed all 8.
        self.head = nn.Sequential(nn.Conv2d(ch + spec_width, hidden, 1), nn.LeakyReLU(0.1),
                                  nn.Conv2d(hidden, 1, 1))

    def forward(self, tokens: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """``tokens`` (B, C, gh, gw), ``image`` (B, S, gh*patch, gw*patch) -> logits (B, 1, H, W)."""
        gh, gw = tokens.shape[-2:]
        if image.shape[-2:] != (gh * self.patch, gw * self.patch):
            raise ValueError(f"image {tuple(image.shape[-2:])} does not match a {gh}x{gw} grid of "
                             f"{self.patch}px patches")
        x = self.reduce(tokens)
        for f, cell, skip, stage in zip(self.factors, self.cells, self.skips, self.stages):
            x = F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False)
            if cell > 1:                                         # fuse the spectrum at this resolution
                x = torch.cat([x, skip(F.avg_pool2d(image, cell))], dim=1)
            x = stage(x)
        x = torch.cat([x, self.pixel_spec(image)], dim=1)       # full-resolution spectral + DINO context
        return self.head(x)


# --------------------------------------------------------------------------- #
# Training / prediction
# --------------------------------------------------------------------------- #
@dataclass
class DecoderConfig:
    width: int = 64            # channels after the first 1x1 reduction of the DINO tokens
    spec_width: int = 16       # channels of every spectral branch
    steps: int = 300           # optimizer steps per fold
    batch: int = 8             # windows per step
    window: int = 8            # window side, in patches (clipped to the scene)
    lr: float = 2e-3
    weight_decay: float = 1e-4
    max_pos_weight: float = 10.0   # roads are rare: weight road pixels by (not-road / road), capped here
    seed: int = 0


def fit_decoder(model: RoadDecoder, tok: torch.Tensor, img: torch.Tensor, target: torch.Tensor,
                train_px: torch.Tensor, cells: np.ndarray, cfg: DecoderConfig,
                rng: np.random.Generator, history: list[float] | None = None) -> RoadDecoder:
    """Train on random windows of the scene; the loss counts only ``train_px`` pixels.

    ``tok`` (C, gh, gw), ``img`` (S, H, W), ``target`` / ``train_px`` (H, W) on the model's device.
    ``cells`` is ``(K, 2)``: the (row, col) of every patch that holds a train pixel; each window is
    placed so that it contains a randomly chosen one of them.
    ``history`` (optional list) is extended with the training loss of every optimizer step, in
    order (``cfg.steps`` values): the curve that :func:`eodino.metrics.save_loss_plot` draws.
    """
    gh, gw = tok.shape[-2:]
    p = model.patch
    wr, wc = min(cfg.window, gh), min(cfg.window, gw)
    mask_f = train_px.float()
    n_pos = float((target * mask_f).sum())
    n_neg = float(mask_f.sum()) - n_pos
    pos_weight = torch.tensor(min(max(n_neg / max(n_pos, 1.0), 1.0), cfg.max_pos_weight), device=tok.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.steps, 1))
    model.train()
    losses = []                                                      # one detached scalar per step (no GPU sync)
    for _ in range(cfg.steps):
        xs, ims, ts, ms = [], [], [], []
        for _ in range(cfg.batch):
            r, c = cells[rng.integers(len(cells))]
            r0 = int(np.clip(r - rng.integers(wr), 0, gh - wr))      # window that contains patch (r, c)
            c0 = int(np.clip(c - rng.integers(wc), 0, gw - wc))
            ys, xs_ = slice(r0 * p, (r0 + wr) * p), slice(c0 * p, (c0 + wc) * p)
            xs.append(tok[:, r0:r0 + wr, c0:c0 + wc])
            ims.append(img[:, ys, xs_])
            ts.append(target[ys, xs_])
            ms.append(mask_f[ys, xs_])
        m = torch.stack(ms)
        logits = model(torch.stack(xs), torch.stack(ims)).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, torch.stack(ts), pos_weight=pos_weight,
                                                  reduction="none")
        loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        losses.append(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    if history is not None and losses:
        history.extend(round(v, 5) for v in torch.stack(losses).float().cpu().tolist())
    return model.eval()


@torch.no_grad()
def predict_scene(model: RoadDecoder, tok: torch.Tensor, img: torch.Tensor, band: int = 16,
                  halo: int = HALO) -> np.ndarray:
    """Road probability for every pixel of the scene, ``(H, W)`` float32.

    The scene is decoded ``band`` patch rows at a time, with ``halo`` extra patch rows on each side
    that are thrown away, so a 7,000-patch scene never needs all its full-resolution maps in
    memory at once. With eval-mode BatchNorm this equals one pass over the whole scene.
    """
    model.eval()
    gh = tok.shape[1]
    p = model.patch
    out = []
    for r0 in range(0, gh, band):
        r1 = min(r0 + band, gh)
        a, b = max(r0 - halo, 0), min(r1 + halo, gh)
        logits = model(tok[None, :, a:b], img[None, :, a * p:b * p])[0, 0]
        out.append(torch.sigmoid(logits[(r0 - a) * p:(r1 - a) * p]).float().cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Fold evaluation
# --------------------------------------------------------------------------- #
def evaluate_road(tokens: np.ndarray, image: np.ndarray, gt: np.ndarray, grid: tuple[int, int],
                  patch: int, road_class: int, folds: list[tuple[np.ndarray, np.ndarray]],
                  cfg: DecoderConfig | None = None, device: torch.device | None = None,
                  ) -> tuple[dict, np.ndarray, np.ndarray]:
    """Fit a fresh decoder per fold on the train patches' pixels; score it on the test patches' pixels.

    ``tokens`` ``(gh*gw, C)`` DINO embeddings, ``image`` ``(H, W, 3)`` uint8 (the cropped image the
    backbone saw), ``gt`` ``(H, W)`` cropped label raster (0 = unlabeled), ``folds`` as from
    :func:`eodino.tiling.make_folds` (indices over the ``gh*gw`` patches).

    Returns ``(summary, pred_px, scored_px)``:
      * ``summary``  : the same JSON layout as :func:`eodino.metrics.evaluate_folds`, but the
        confusion matrix / support / precision / recall / F1 count PIXELS, and the two classes are
        ``0`` = labeled not-road and the road class id. ``metric_unit`` = ``"pixel"``. Each
        ``per_fold`` record also carries ``loss_curve``: the decoder's training loss at every step
        (``None`` for a skipped fold), which :func:`eodino.metrics.save_loss_plot` draws.
      * ``pred_px``  : ``(H, W)`` int8, ``1`` road / ``0`` not road for every pixel of a test patch,
        ``-1`` for pixels that were never in a test patch (all of them are set under CV).
      * ``scored_px``: ``(H, W)`` bool, the labeled pixels of test patches (what the metrics count).
    """
    cfg = cfg or DecoderConfig()
    gh, gw = grid
    h, w = gh * patch, gw * patch
    if tokens.shape[0] != gh * gw or image.shape[:2] != (h, w) or gt.shape != (h, w):
        raise ValueError(f"tokens {tokens.shape} / image {image.shape} / labels {gt.shape} do not fit a "
                         f"{gh}x{gw} grid of {patch}px patches")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labeled = gt > 0
    target_np = (gt == road_class)
    pid = np.repeat(np.repeat(np.arange(gh * gw).reshape(gh, gw), patch, axis=0), patch, axis=1)
    cell_labeled = labeled.reshape(gh, patch, gw, patch).any(axis=(1, 3)).reshape(-1)   # patch has a label
    class_ids = [0, int(road_class)]
    target = torch.from_numpy(target_np.astype(np.float32)).to(device)
    img_f = image.astype(np.float32) / 255.0                                           # (H, W, 3) in [0, 1]

    confusion = np.zeros((2, 2), dtype=np.int64)
    pred_px = np.full((h, w), -1, dtype=np.int8)
    scored_px = np.zeros((h, w), dtype=bool)
    tested = np.zeros(gh * gw, dtype=bool)
    per_fold, oas, aas, fold_prf = [], [], [], []
    n_params = 0
    for n, (tr_all, te_all) in enumerate(folds, start=1):
        in_tr, in_te = np.zeros(gh * gw, bool), np.zeros(gh * gw, bool)
        in_tr[tr_all], in_te[te_all] = True, True
        tr_px, te_px = in_tr[pid] & labeled, in_te[pid] & labeled          # labeled pixels on each side
        rec = {
            "fold": n, "train_tiles": int(len(tr_all)), "test_tiles": int(len(te_all)),
            "labeled_train": int(cell_labeled[tr_all].sum()), "labeled_test": int(cell_labeled[te_all].sum()),
            "train_px": int(tr_px.sum()), "test_px": int(te_px.sum()),
            "missing_in_train": [c for c, v in zip(class_ids, (0, 1)) if not (target_np[tr_px] == v).any()],
            "missing_in_test": [c for c, v in zip(class_ids, (0, 1)) if not (target_np[te_px] == v).any()],
            "oa": None, "aa": None, "precision": None, "recall": None, "f1": None, "skipped": None,
            "loss_curve": None,                                            # training loss per step (None if skipped)
        }
        if np.unique(target_np[tr_px]).size < 2:
            rec["skipped"] = "fewer than 2 classes (road / not road) among labeled train pixels"
        elif not te_px.any():
            rec["skipped"] = "no labeled test pixels"
        if rec["skipped"]:
            per_fold.append(rec)
            continue

        # Standardize with TRAIN statistics only (like the other heads' StandardScaler).
        t_mu, t_sd = tokens[tr_all].mean(axis=0), tokens[tr_all].std(axis=0) + 1e-6
        tok = torch.from_numpy(((tokens - t_mu) / t_sd).astype(np.float32)).to(device)
        tok = tok.reshape(gh, gw, -1).permute(2, 0, 1).contiguous()                    # (C, gh, gw)
        px = img_f[in_tr[pid]]                                                          # train-patch pixels
        i_mu, i_sd = px.mean(axis=0), px.std(axis=0) + 1e-6
        img = torch.from_numpy(((img_f - i_mu) / i_sd).astype(np.float32)).to(device).permute(2, 0, 1).contiguous()

        torch.manual_seed(cfg.seed + n)
        model = RoadDecoder(tokens.shape[1], patch, spectral_ch=3, width=cfg.width,
                            spec_width=cfg.spec_width).to(device)
        n_params = sum(q.numel() for q in model.parameters())
        cells = np.argwhere(tr_px.reshape(gh, patch, gw, patch).any(axis=(1, 3)))      # patches with train pixels
        rec["loss_curve"] = []                                                          # fit_decoder fills it in
        fit_decoder(model, tok, img, target, torch.from_numpy(tr_px).to(device), cells, cfg,
                    np.random.default_rng([cfg.seed, n]), history=rec["loss_curve"])
        road = predict_scene(model, tok, img) >= 0.5                                   # (H, W) bool

        # 2 x 2 confusion over the labeled test pixels: row = truth, column = prediction.
        cm = np.bincount(target_np[te_px].astype(np.int64) * 2 + road[te_px], minlength=4).reshape(2, 2)
        confusion += cm
        in_te_px = in_te[pid]
        pred_px[in_te_px] = road[in_te_px]
        scored_px |= te_px
        tested |= in_te & cell_labeled
        fold_prf.append(metrics.score_fold(rec, cm))
        oas.append(rec["oa"])
        aas.append(rec["aa"])
        per_fold.append(rec)
        del model, tok, img

    summary = metrics.summarize_folds("road", class_ids, confusion, per_fold, fold_prf, oas, aas, len(folds))
    summary.update({
        "metric_unit": "pixel",                       # confusion / support / P / R / F1 count pixels
        "class_names": ["not road", "road"],
        "n_scored_px": int(confusion.sum()),
        "n_scored_tiles": int(tested.sum()),          # distinct test patches that held a labeled pixel
        "road_decoder": {**asdict(cfg), "in_dim": int(tokens.shape[1]), "params": int(n_params),
                         "upsample_factors": upsample_factors(patch), "spectral_channels": 3},
    })
    return summary, pred_px, scored_px
