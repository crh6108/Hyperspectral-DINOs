"""
Tests for the --head road upsampling decoder (eodino.road_decoder). CPU only, no weights.

  python tests/test_road_decoder.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eodino import road_decoder as rd  # noqa: E402


def test_upsample_factors_multiply_back_to_the_patch_size():
    assert rd.upsample_factors(14) == [2, 7] and rd.upsample_factors(7) == [7]
    assert rd.upsample_factors(2) == [2] and rd.upsample_factors(1) == []
    for p in (1, 2, 7, 14, 16, 28):
        assert int(np.prod(rd.upsample_factors(p) or [1])) == p


def test_output_is_one_logit_per_pixel_for_every_patch_size():
    for patch in (1, 2, 7, 14):
        gh, gw = 3, 4
        m = rd.RoadDecoder(in_dim=10, patch=patch, width=16, spec_width=4).eval()
        out = m(torch.randn(2, 10, gh, gw), torch.randn(2, 3, gh * patch, gw * patch))
        assert out.shape == (2, 1, gh * patch, gw * patch), (patch, out.shape)


def test_head_is_an_mlp_with_a_two_unit_hidden_layer():
    m = rd.RoadDecoder(in_dim=10, patch=14)
    assert m.head[0].out_channels == 2 and m.head[2].in_channels == 2 and m.head[2].out_channels == 1


def test_wrong_image_size_is_refused():
    m = rd.RoadDecoder(in_dim=10, patch=14)
    try:
        m(torch.randn(1, 10, 3, 3), torch.randn(1, 3, 40, 42))
    except ValueError as e:
        assert "grid" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_spectral_values_reach_the_output_even_when_the_tokens_are_identical():
    # Same DINO tokens everywhere, different pixel values -> the fused features must differ.
    torch.manual_seed(0)
    m = rd.RoadDecoder(in_dim=8, patch=14, width=16, spec_width=8).eval()
    tok = torch.randn(1, 8, 2, 2)
    a, b = torch.randn(1, 3, 28, 28), torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        assert (m(tok, a) - m(tok, b)).abs().max() > 1e-4


def test_dino_context_reaches_the_output_even_when_the_pixels_are_identical():
    torch.manual_seed(0)
    m = rd.RoadDecoder(in_dim=8, patch=14, width=16, spec_width=8).eval()
    img = torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        assert (m(torch.randn(1, 8, 2, 2), img) - m(torch.randn(1, 8, 2, 2), img)).abs().max() > 1e-4


def test_banded_prediction_equals_one_pass():
    torch.manual_seed(0)
    gh, gw, p = 11, 5, 14
    m = rd.RoadDecoder(in_dim=8, patch=p, width=16, spec_width=4)
    for mod in m.modules():                                   # non-trivial BatchNorm statistics
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.3)
            mod.running_var.uniform_(0.5, 2.0)
    m.eval()
    tok, img = torch.randn(8, gh, gw), torch.randn(3, gh * p, gw * p)
    with torch.no_grad():
        whole = torch.sigmoid(m(tok[None], img[None])[0, 0]).numpy()
    banded = rd.predict_scene(m, tok, img, band=3)
    assert banded.shape == whole.shape
    assert np.abs(banded - whole).max() < 1e-4, np.abs(banded - whole).max()


def test_fit_decoder_learns_from_spectra_and_ignores_pixels_outside_the_train_mask():
    # 28 px wide, patch 7: dark strip (not road) | bright strip (road) | bright strip with a WRONG label,
    # excluded from training. Tokens are pure noise, so only the pixel values can carry the answer.
    torch.manual_seed(0)
    gh, gw, p = 4, 4, 7
    img = torch.zeros(3, gh * p, gw * p)
    img[:, :, 7:] = 2.0                                        # columns 0-6 dark, 7-27 bright
    target = torch.zeros(gh * p, gw * p)
    target[:, 7:21] = 1.0                                      # road = middle strip
    train = torch.zeros(gh * p, gw * p, dtype=torch.bool)
    train[:, :21] = True                                       # last strip (cols 21-27) is NOT trained on ...
    # ... and its label is the opposite of what the bright pixels say (target stays 0 there)
    tok = torch.randn(6, gh, gw)
    m = rd.RoadDecoder(in_dim=6, patch=p, width=16, spec_width=8)
    cells = np.argwhere(train.reshape(gh, p, gw, p).any(dim=3).any(dim=1).numpy())
    cfg = rd.DecoderConfig(width=16, steps=250, batch=4, window=4, lr=5e-3)
    rd.fit_decoder(m, tok, img, target, train, cells, cfg, np.random.default_rng(0))
    with torch.no_grad():
        pred = (m(tok[None], img[None])[0, 0] > 0).float()
    assert pred[:, :7].mean() < 0.1                            # dark pixels: not road
    assert pred[:, 7:21].mean() > 0.9                          # bright pixels: road
    assert pred[:, 21:].mean() > 0.9                           # masked-out wrong labels did not leak into the loss


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
