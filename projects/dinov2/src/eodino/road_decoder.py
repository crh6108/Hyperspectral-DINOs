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
every labeled pixel of the validation scene, as a binary problem (road vs. labeled not-road; each scene
names its own road class). Unlabeled pixels (GT 0) are ignored. Tokens and pixels are standardized
with statistics pooled over the TRAIN scenes only (like a scaler fitted on the train side). The
backbone is never changed; only this decoder is trained, from scratch, once per fold.

Caveat the protocol cannot remove: every scene has its OWN 3-channel PCA, so channel k of one scene
is not the same spectral direction as channel k of another (and signs are arbitrary). The pixel
branch therefore carries scene-specific information, and a validation scene is a real domain shift.

Training and prediction both work on WHOLE scenes: one optimizer step is one pass over one entire
training scene (every labeled pixel of it counts, once), and an epoch visits every training scene once,
in a shuffled order. There is no cropping, so no region is seen twice per epoch and no pixel is left out.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import metrics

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

    Tokens and image are stored RAW (image in [0, 1]); each fold standardizes the scenes it uses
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
    epochs: int = 25           # passes over the train scenes; every pass is one optimizer step per scene
    lr: float = 2e-3
    weight_decay: float = 1e-4
    max_pos_weight: float = 10.0   # roads are rare: weight road pixels by (not-road / road), capped here
    seed: int = 0
    val_every: int = 4         # score the validation scene's loss every this many steps; 0 = never


def _scene_loss(logits: torch.Tensor, s: DeviceScene, pos_weight: torch.Tensor) -> torch.Tensor:
    """Weighted BCE of a ``(H, W)`` logit map, averaged over the scene's LABELED pixels only."""
    loss = F.binary_cross_entropy_with_logits(logits, s.road.float(), pos_weight=pos_weight, reduction="none")
    m = s.lab.float()
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def fit_decoder(model: RoadDecoder, train: list[DeviceScene], norm: Norm, cfg: DecoderConfig,
                rng: np.random.Generator, history: list[float] | None = None,
                val: DeviceScene | None = None, val_history: list[float] | None = None) -> RoadDecoder:
    """Train on WHOLE scenes: one optimizer step = one forward/backward pass over one entire train scene.

    An epoch visits every train scene exactly once, in a freshly shuffled order, so every labeled pixel
    of every train scene counts once per epoch (nothing is cropped, so nothing is seen twice or skipped).
    Only LABELED pixels enter the loss, which is the weighted BCE averaged over the scene's labeled
    pixels. A big scene therefore moves the weights through the same single step as a small one, but
    its loss averages over more pixels.

    ``history`` (optional list) is extended with the training loss of every optimizer step, in order
    (``cfg.epochs * len(train)`` values): the curve that :func:`eodino.metrics.save_loss_plot` draws.

    ``val`` (optional, with ``val_history``) is the VALIDATION scene, which in leave-one-scene-out is the
    validation scene: every ``cfg.val_every`` optimizer steps (after steps ``val_every``, ``2 * val_every``,
    ...) the model is put in eval mode, the scene's loss is computed in one no-grad pass with the SAME
    ``pos_weight`` and labeled-pixel averaging as the training loss, and appended to ``val_history``.
    It is only watched: it never changes the weights, the schedule or which weights are kept.
    """
    if not train:
        raise ValueError("fit_decoder needs at least one train scene")
    dev = train[0].tok.device
    n_lab, n_pos = sum(s.n_lab for s in train), sum(s.n_road for s in train)
    pos_weight = torch.tensor(min(max((n_lab - n_pos) / max(n_pos, 1), 1.0), cfg.max_pos_weight), device=dev)
    total = max(cfg.epochs * len(train), 1)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    model.train()
    losses, val_losses = [], []                                      # detached scalars (no GPU sync per step)
    watch = val is not None and val_history is not None and cfg.val_every > 0
    if watch:
        v_tok, v_img = norm.tokens(val.tok)[None], norm.image(val.img)[None]     # standardized once, train stats
    step = 0
    for _ in range(cfg.epochs):
        for i in rng.permutation(len(train)):
            s = train[int(i)]
            logits = model(norm.tokens(s.tok)[None], norm.image(s.img)[None])[0, 0]      # (H, W) for the whole scene
            loss = _scene_loss(logits, s, pos_weight)
            losses.append(loss.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if watch and step % cfg.val_every == 0:
                model.eval()                                         # running BN statistics, as at prediction time
                with torch.no_grad():
                    val_losses.append(_scene_loss(model(v_tok, v_img)[0, 0], val, pos_weight))
                model.train()
    if history is not None and losses:
        history.extend(round(v, 5) for v in torch.stack(losses).float().cpu().tolist())
    if val_history is not None and val_losses:
        val_history.extend(round(v, 5) for v in torch.stack(val_losses).float().cpu().tolist())
    return model.eval()


@torch.no_grad()
def predict_scene(model: RoadDecoder, tok: torch.Tensor, img: torch.Tensor) -> np.ndarray:
    """Road probability for every pixel of the scene, ``(H, W)`` float32, from one pass over the whole scene."""
    model.eval()
    return torch.sigmoid(model(tok[None], img[None])[0, 0]).float().cpu().numpy()


# --------------------------------------------------------------------------- #
# Leave-one-scene-out
# --------------------------------------------------------------------------- #
def loso_folds(scenes: list[SceneData], cfg: DecoderConfig | None = None,
               device: torch.device | None = None):
    """Leave-one-scene-out: yield one result per scene, in order, as soon as its fold is finished.

    Fold ``n`` holds out ``scenes[n - 1]``: a fresh decoder is fitted on the labeled pixels of every
    other scene, then asked for a road / not-road call on every pixel of the validation scene, which is
    scored on that scene's labeled pixels. Yielding fold by fold lets the caller write each scene's
    files as it completes, so a long run that dies at fold 9 keeps the first 8.

    Each yielded dict holds:
      * ``scene``     : the validation scene's name;
      * ``rec``       : the fold record (scene, train scenes, pixel counts, OA / AA / macro P, R, F1,
                        ``loss_curve``, ``skipped``) -- the layout of ``metrics.summarize_folds``;
      * ``cm``        : the 2 x 2 confusion matrix over the validation labeled pixels (row = truth,
                        column = prediction; 0 = not road, 1 = road), or ``None`` if the fold was skipped;
      * ``prf``       : per-class ``(precision, recall, f1)`` arrays for ``cm``, or ``None``;
      * ``pred_px``   : ``(H, W)`` int8, ``1`` road / ``0`` not road for EVERY pixel of the scene (None if skipped);
      * ``scored_px`` : ``(H, W)`` bool, the labeled pixels the metrics count;
      * ``n_params``  : the decoder's parameter count.
    A fold is skipped (not an error) when the train side lacks road or not-road pixels, or the validation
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
            "val_loss_curve": None,                                      # validation scene's loss every val_every steps
            "val_every": cfg.val_every,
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
        rec["val_loss_curve"] = []
        fit_decoder(model, train, norm, cfg, np.random.default_rng([cfg.seed, n]), history=rec["loss_curve"],
                    val=held if held.n_lab > 0 else None, val_history=rec["val_loss_curve"])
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
