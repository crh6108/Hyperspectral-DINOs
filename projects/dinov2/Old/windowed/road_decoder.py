"""
road_decoder -- the pixel-level road head (``--head road``), trained and scored LEAVE-ONE-SCENE-OUT.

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

"Spectral" here means the pixel values of the image given to the scene: the 3-channel PCA of
the hyperspectral cube (the same pixels DINOv2 sees). Nothing else of the cube reaches this code.

Protocol -- LEAVE ONE SCENE OUT (:func:`loso_folds`). The road benchmarks are the folds: for each
scene in turn a fresh decoder is fitted on the labeled PIXELS of all the OTHER scenes and scored on
every labeled pixel of the held-out scene, as a binary problem (road vs. labeled not-road; each scene
names its own road class). Unlabeled pixels (GT 0) are ignored. Tokens and pixels are standardized
with statistics pooled over the TRAIN scenes only (like a scaler fitted on the train side). The
backbone is never changed; only this decoder is trained, from scratch, once per fold.

Caveat the protocol cannot remove: every scene has its OWN 3-channel PCA, so channel k of one scene
is not the same spectral direction as channel k of another (and signs are arbitrary). The pixel
branch therefore carries scene-specific information, and a held-out scene is a real domain shift.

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
# Scenes, held on the device
# --------------------------------------------------------------------------- #
@dataclass
class SceneData:
    """One prepared scene, as the decoder needs it (all arrays already cropped to whole patches)."""
    name: str
    road_class: int            # this scene's GT class id for roads (the subset file says which)
    tokens: np.ndarray         # (gh*gw, C) float32 DINO patch embeddings, row-major
    image: np.ndarray          # (H, W, 3) uint8: the cropped picture the backbone saw
    gt: np.ndarray             # (H, W) int: cropped labels, 0 = unlabeled
    grid: tuple[int, int]      # (gh, gw) patch grid
    patch: int

    def __post_init__(self):
        gh, gw = self.grid
        h, w = gh * self.patch, gw * self.patch
        if self.tokens.shape[0] != gh * gw or self.image.shape[:2] != (h, w) or self.gt.shape != (h, w):
            raise ValueError(f"{self.name}: tokens {self.tokens.shape} / image {self.image.shape} / "
                             f"labels {self.gt.shape} do not fit a {gh}x{gw} grid of {self.patch}px patches")
        if self.road_class <= 0:
            raise ValueError(f"{self.name}: the road class id must be a positive GT class, got {self.road_class}")


def _moments(a: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """``(rows, per-column sum, per-column sum of squares)`` in float64, summed in row chunks.

    Sufficient statistics: they let a fold's pooled mean / std over the train scenes be built by
    adding the scenes' numbers, instead of re-reading every train pixel for each of the folds.
    """
    a = a.reshape(len(a), -1)
    s, q = np.zeros(a.shape[1]), np.zeros(a.shape[1])
    for i in range(0, len(a), 8192):
        c = a[i:i + 8192].astype(np.float64)
        s += c.sum(axis=0)
        q += (c * c).sum(axis=0)
    return len(a), s, q


class DeviceScene:
    """A :class:`SceneData` as tensors on ``device``, plus what training needs to know about it.

    Tokens and image are stored RAW (image in [0, 1]); each fold standardizes the windows it draws
    with its own :class:`Norm`, so one copy of every scene serves all the folds.
    """

    def __init__(self, sd: SceneData, device: torch.device):
        gh, gw = sd.grid
        p = sd.patch
        self.name, self.road_class, self.patch, self.grid = sd.name, sd.road_class, p, sd.grid
        tok = np.ascontiguousarray(sd.tokens.astype(np.float32, copy=False).reshape(gh, gw, -1).transpose(2, 0, 1))
        img = np.ascontiguousarray((sd.image.astype(np.float32) / 255.0).transpose(2, 0, 1))
        self.tok = torch.from_numpy(tok).to(device)                         # (C, gh, gw)
        self.img = torch.from_numpy(img).to(device)                         # (3, H, W) in [0, 1]
        lab, road = sd.gt > 0, sd.gt == sd.road_class                       # road is a subset of lab
        self.lab = torch.from_numpy(lab).to(device)                         # (H, W) bool: labeled pixels
        self.road = torch.from_numpy(road).to(device)                       # (H, W) bool: labeled road pixels
        self.cells = np.argwhere(lab.reshape(gh, p, gw, p).any(axis=(1, 3)))   # (row, col) of patches with a label
        self.n_lab, self.n_road = int(lab.sum()), int(road.sum())
        self.tok_moments = _moments(sd.tokens)
        self.img_moments = _moments(img.reshape(3, -1).T)


@dataclass
class Norm:
    """Standardization fitted on the TRAIN scenes only: per-channel mean / std of tokens and pixels."""
    t_mu: torch.Tensor
    t_sd: torch.Tensor
    i_mu: torch.Tensor
    i_sd: torch.Tensor

    @classmethod
    def from_scenes(cls, scenes: list[DeviceScene], device: torch.device) -> "Norm":
        def pooled(which: str):
            ms = [getattr(s, which) for s in scenes]
            n, s, q = sum(m[0] for m in ms), sum(m[1] for m in ms), sum(m[2] for m in ms)
            mu = s / n
            sd = np.sqrt(np.maximum(q / n - mu * mu, 0.0)) + 1e-6
            as_t = lambda v: torch.from_numpy(v.astype(np.float32)).to(device).view(-1, 1, 1)  # noqa: E731
            return as_t(mu), as_t(sd)
        (t_mu, t_sd), (i_mu, i_sd) = pooled("tok_moments"), pooled("img_moments")
        return cls(t_mu, t_sd, i_mu, i_sd)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:           # (..., C, h, w)
        return (x - self.t_mu) / self.t_sd

    def image(self, x: torch.Tensor) -> torch.Tensor:            # (..., 3, H, W)
        return (x - self.i_mu) / self.i_sd


# --------------------------------------------------------------------------- #
# Training / prediction
# --------------------------------------------------------------------------- #
@dataclass
class DecoderConfig:
    width: int = 64            # channels after the first 1x1 reduction of the DINO tokens
    spec_width: int = 16       # channels of every spectral branch
    steps: int = 300           # optimizer steps per fold
    batch: int = 8             # windows per step
    window: int = 8            # window side, in patches (clipped to the smallest train scene)
    lr: float = 2e-3
    weight_decay: float = 1e-4
    max_pos_weight: float = 10.0   # roads are rare: weight road pixels by (not-road / road), capped here
    seed: int = 0


def fit_decoder(model: RoadDecoder, train: list[DeviceScene], norm: Norm, cfg: DecoderConfig,
                rng: np.random.Generator, history: list[float] | None = None) -> RoadDecoder:
    """Train on random windows drawn from the ``train`` scenes; only their LABELED pixels count in the loss.

    Every step draws ``cfg.batch`` windows. A window picks one train scene uniformly (so a big scene
    such as Chikusei does not drown the small ones), then a random patch that holds a labeled pixel,
    and is placed so that it contains that patch. Windows are standardized with ``norm`` as they are
    cut, so they can be stacked even though they come from different scenes.
    ``history`` (optional list) is extended with the training loss of every optimizer step, in order
    (``cfg.steps`` values): the curve that :func:`eodino.metrics.save_loss_plot` draws.
    """
    if not train:
        raise ValueError("fit_decoder needs at least one train scene")
    dev = train[0].tok.device
    wr = min([cfg.window] + [s.grid[0] for s in train])               # one window size for the whole batch
    wc = min([cfg.window] + [s.grid[1] for s in train])
    n_lab, n_pos = sum(s.n_lab for s in train), sum(s.n_road for s in train)
    pos_weight = torch.tensor(min(max((n_lab - n_pos) / max(n_pos, 1), 1.0), cfg.max_pos_weight), device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.steps, 1))
    model.train()
    losses = []                                                      # one detached scalar per step (no GPU sync)
    for _ in range(cfg.steps):
        toks, ims, ts, ms = [], [], [], []
        for _ in range(cfg.batch):
            s = train[rng.integers(len(train))]
            gh, gw = s.grid
            p = s.patch
            r, c = s.cells[rng.integers(len(s.cells))]
            r0 = int(np.clip(r - rng.integers(wr), 0, gh - wr))      # window that contains patch (r, c)
            c0 = int(np.clip(c - rng.integers(wc), 0, gw - wc))
            ys, xs = slice(r0 * p, (r0 + wr) * p), slice(c0 * p, (c0 + wc) * p)
            toks.append(norm.tokens(s.tok[:, r0:r0 + wr, c0:c0 + wc]))
            ims.append(norm.image(s.img[:, ys, xs]))
            ts.append(s.road[ys, xs])
            ms.append(s.lab[ys, xs])
        m = torch.stack(ms).float()
        logits = model(torch.stack(toks), torch.stack(ims)).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, torch.stack(ts).float(), pos_weight=pos_weight,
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
# Leave-one-scene-out
# --------------------------------------------------------------------------- #
def loso_folds(scenes: list[SceneData], cfg: DecoderConfig | None = None,
               device: torch.device | None = None):
    """Leave-one-scene-out: yield one result per scene, in order, as soon as its fold is finished.

    Fold ``n`` holds out ``scenes[n - 1]``: a fresh decoder is fitted on the labeled pixels of every
    other scene, then asked for a road / not-road call on every pixel of the held-out scene, which is
    scored on that scene's labeled pixels. Yielding fold by fold lets the caller write each scene's
    files as it completes, so a long run that dies at fold 9 keeps the first 8.

    Each yielded dict holds:
      * ``scene``     : the held-out scene's name;
      * ``rec``       : the fold record (scene, train scenes, pixel counts, OA / AA / macro P, R, F1,
                        ``loss_curve``, ``skipped``) -- the layout of ``metrics.summarize_folds``;
      * ``cm``        : the 2 x 2 confusion matrix over the held-out labeled pixels (row = truth,
                        column = prediction; 0 = not road, 1 = road), or ``None`` if the fold was skipped;
      * ``prf``       : per-class ``(precision, recall, f1)`` arrays for ``cm``, or ``None``;
      * ``pred_px``   : ``(H, W)`` int8, ``1`` road / ``0`` not road for EVERY pixel of the scene (None if skipped);
      * ``scored_px`` : ``(H, W)`` bool, the labeled pixels the metrics count;
      * ``n_params``  : the decoder's parameter count.
    A fold is skipped (not an error) when the train side lacks road or not-road pixels, or the held-out
    scene has no labeled pixel.
    """
    cfg = cfg or DecoderConfig()
    if len(scenes) < 2:
        raise ValueError(f"leave-one-scene-out needs at least 2 scenes, got {len(scenes)}")
    names = [s.name for s in scenes]
    if len(set(names)) != len(names):
        raise ValueError(f"scene names must be unique, got {names}")
    if len({s.patch for s in scenes}) != 1 or len({s.tokens.shape[1] for s in scenes}) != 1:
        raise ValueError("every scene must use the same patch size and embedding width")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim, patch = scenes[0].tokens.shape[1], scenes[0].patch
    dev = [DeviceScene(s, device) for s in scenes]

    for n, held in enumerate(dev, start=1):
        train = [d for d in dev if d is not held and d.n_lab > 0]
        tr_lab, tr_road = sum(d.n_lab for d in train), sum(d.n_road for d in train)
        rid = held.road_class
        rec = {
            "fold": n, "held_out": held.name, "road_class": rid,
            "train_scenes": [d.name for d in train],
            "train_px": tr_lab, "test_px": held.n_lab,
            "road_px_train": tr_road, "road_px_test": held.n_road,
            "missing_in_train": [c for c, k in ((0, tr_lab - tr_road), (rid, tr_road)) if k == 0],
            "missing_in_test": [c for c, k in ((0, held.n_lab - held.n_road), (rid, held.n_road)) if k == 0],
            "oa": None, "aa": None, "precision": None, "recall": None, "f1": None,
            "skipped": None,
            "loss_curve": None,                                          # training loss per step (None if skipped)
        }
        if tr_road == 0 or tr_lab - tr_road == 0:
            rec["skipped"] = "fewer than 2 classes (road / not road) among labeled train pixels"
        elif held.n_lab == 0:
            rec["skipped"] = "no labeled test pixels"
        if rec["skipped"]:
            yield {"scene": held.name, "rec": rec, "cm": None, "prf": None, "pred_px": None,
                   "scored_px": None, "n_params": 0}
            continue

        norm = Norm.from_scenes(train, device)                           # TRAIN-scene statistics only
        torch.manual_seed(cfg.seed + n)
        model = RoadDecoder(in_dim, patch, spectral_ch=3, width=cfg.width, spec_width=cfg.spec_width).to(device)
        n_params = sum(q.numel() for q in model.parameters())
        rec["loss_curve"] = []                                           # fit_decoder fills it in
        fit_decoder(model, train, norm, cfg, np.random.default_rng([cfg.seed, n]), history=rec["loss_curve"])
        road = predict_scene(model, norm.tokens(held.tok), norm.image(held.img)) >= 0.5      # (H, W) bool

        lab, truth = held.lab.cpu().numpy(), held.road.cpu().numpy()
        cm = np.bincount(truth[lab].astype(np.int64) * 2 + road[lab], minlength=4).reshape(2, 2)
        prf = metrics.score_fold(rec, cm)
        yield {"scene": held.name, "rec": rec, "cm": cm, "prf": prf, "pred_px": road.astype(np.int8),
               "scored_px": lab, "n_params": n_params}
        del model, norm
        if device.type == "cuda":
            torch.cuda.empty_cache()


def fold_summary(res: dict, cfg: DecoderConfig, in_dim: int, patch: int) -> dict:
    """The per-scene ``metrics.json`` content for one scored fold of :func:`loso_folds`.

    Same layout as :func:`eodino.metrics.summarize_folds` (one fold, so no ``*_std``), counted in
    PIXELS, with the two classes ``0`` = labeled not-road and the scene's road class id.
    """
    rec = res["rec"]
    summary = metrics.summarize_folds("road", [0, rec["road_class"]], res["cm"], [rec], [res["prf"]],
                                      [rec["oa"]], [rec["aa"]], 1)
    summary.update({
        "metric_unit": "pixel",                       # confusion / support / P / R / F1 count pixels
        "class_names": ["not road", "road"],
        "road_class": rec["road_class"],
        "n_scored_px": int(res["cm"].sum()),          # = n_scored_tiles (kept so both names resolve)
        "evaluation": "leave-one-scene-out",
        "split": {"scheme": "leave-one-scene-out", "held_out": rec["held_out"],
                  "train_scenes": rec["train_scenes"], "seed": cfg.seed},
        "road_decoder": {**asdict(cfg), "in_dim": int(in_dim), "params": int(res["n_params"]),
                         "upsample_factors": upsample_factors(patch), "spectral_channels": 3},
    })
    return summary
