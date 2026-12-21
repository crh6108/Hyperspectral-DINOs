"""
Tests for the --head road decoder and its leave-one-scene-out protocol (eodino.road_decoder).
CPU only, no weights.

  python tests/test_road_decoder.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eodino import road_decoder as rd  # noqa: E402

CPU = torch.device("cpu")
P = 7                                                          # patch size of the synthetic scenes
CFG = rd.DecoderConfig(width=16, spec_width=8, epochs=40, lr=5e-3)       # 2 train scenes -> 80 optimizer steps


# --------------------------------------------------------------------------- #
# Synthetic scenes: road = a bright vertical stripe, visible in both the pixels and the tokens
# --------------------------------------------------------------------------- #
def make_scene(name, road_class, seed=0, grid=(4, 4), invert=False, unlabeled_cols=0):
    """A scene whose road class id is ``road_class`` (other labeled pixels use ``road_class + 1``).

    Pixels in columns 7..20 are bright; with ``invert`` the labels say the OPPOSITE (road = the dark
    part), which no decoder trained on the other scenes can predict. ``unlabeled_cols`` blanks (GT 0)
    that many columns on the right edge.
    """
    gh, gw = grid
    h, w = gh * P, gw * P
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 30, np.uint8)
    img[:, 7:21] = 220
    img = np.clip(img.astype(int) + rng.integers(-10, 10, img.shape), 1, 255).astype(np.uint8)
    other = road_class + 1
    gt = np.full((h, w), other, np.int64)
    bright = np.zeros((h, w), bool)
    bright[:, 7:21] = True
    gt[bright != invert] = road_class                          # road = bright (or, inverted, = dark)
    if unlabeled_cols:
        gt[:, w - unlabeled_cols:] = 0
    # Tokens like a real backbone's: similar pixels give similar tokens, in EVERY scene. Channel 0 is the
    # share of bright pixels in the patch; the other five are small independent noise. (Tokens that are
    # LARGE independent noise per scene are not realistic: with ~30 patches per scene the decoder
    # memorizes those random vectors and then fails on a validation scene's fresh noise -- not a LOSO bug.)
    frac = (img[..., 0] > 100).reshape(gh, P, gw, P).mean(axis=(1, 3)).reshape(-1)
    tokens = np.column_stack([frac, rng.normal(0, 0.05, (gh * gw, 5))]).astype(np.float32)
    return rd.SceneData(name, road_class, tokens, img, gt, grid, P)


def scenes3():
    return [make_scene("A", 1, seed=1), make_scene("B", 5, seed=2, grid=(3, 5)), make_scene("C", 3, seed=3)]


# --------------------------------------------------------------------------- #
# The network
# --------------------------------------------------------------------------- #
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


def test_predict_scene_is_one_probability_per_pixel_from_one_whole_scene_pass():
    torch.manual_seed(0)
    gh, gw, p = 11, 5, 14
    m = rd.RoadDecoder(in_dim=8, patch=p, width=16, spec_width=4)
    tok, img = torch.randn(8, gh, gw), torch.randn(3, gh * p, gw * p)
    out = rd.predict_scene(m, tok, img)
    assert out.shape == (gh * p, gw * p) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0 and np.isfinite(out).all()
    assert not m.training                                      # predict_scene leaves the model in eval mode
    with torch.no_grad():
        ref = torch.sigmoid(m(tok[None], img[None])[0, 0]).numpy()
    assert np.allclose(out, ref, atol=1e-6)


# --------------------------------------------------------------------------- #
# Scenes and normalization
# --------------------------------------------------------------------------- #
def test_scene_data_rejects_misfit_arrays_and_a_non_positive_road_class():
    s = make_scene("A", 1)
    for bad in (dict(tokens=s.tokens[:-1]), dict(image=s.image[:-1]), dict(gt=s.gt[:, :-1])):
        try:
            rd.SceneData("A", 1, **{**dict(tokens=s.tokens, image=s.image, gt=s.gt, grid=s.grid, patch=P), **bad})
        except ValueError as e:
            assert "do not fit" in str(e)
        else:
            raise AssertionError(f"expected ValueError for {list(bad)}")
    try:
        rd.SceneData("A", 0, s.tokens, s.image, s.gt, s.grid, P)
    except ValueError as e:
        assert "positive" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_device_scene_counts_labeled_and_road_pixels_with_its_own_road_class():
    d = rd.DeviceScene(make_scene("B", 5, grid=(3, 5), unlabeled_cols=7), CPU)
    sd_gt = make_scene("B", 5, grid=(3, 5), unlabeled_cols=7).gt
    assert d.n_lab == int((sd_gt > 0).sum()) and d.n_road == int((sd_gt == 5).sum())
    assert d.n_lab < sd_gt.size                                # the unlabeled strip is not counted
    assert (d.road & ~d.lab).sum() == 0                        # road is always a subset of labeled


def test_norm_pools_the_TRAIN_scenes_only_and_matches_a_direct_computation():
    a, b, c = scenes3()
    da, db, dc = (rd.DeviceScene(s, CPU) for s in (a, b, c))
    norm = rd.Norm.from_scenes([da, db], CPU)                   # c is the validation scene: it must not move the statistics
    toks = np.concatenate([a.tokens, b.tokens]).astype(np.float64)
    assert np.allclose(norm.t_mu.view(-1).numpy(), toks.mean(axis=0), atol=1e-5)
    assert np.allclose(norm.t_sd.view(-1).numpy(), toks.std(axis=0) + 1e-6, atol=1e-5)
    px = np.concatenate([s.image.reshape(-1, 3) for s in (a, b)]).astype(np.float64) / 255.0
    assert np.allclose(norm.i_mu.view(-1).numpy(), px.mean(axis=0), atol=1e-5)
    assert np.allclose(norm.i_sd.view(-1).numpy(), px.std(axis=0) + 1e-6, atol=1e-5)
    with_c = rd.Norm.from_scenes([da, db, dc], CPU)
    assert not torch.allclose(norm.t_mu, with_c.t_mu)           # including the validation scene WOULD change them


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def test_fit_decoder_records_one_falling_loss_per_step_and_learns_from_pixels_across_scenes():
    torch.manual_seed(0)
    train = [rd.DeviceScene(s, CPU) for s in scenes3()[:2]]     # different grids AND different road class ids
    norm = rd.Norm.from_scenes(train, CPU)
    m = rd.RoadDecoder(6, P, width=16, spec_width=8)
    history = []
    rd.fit_decoder(m, train, norm, CFG, np.random.default_rng(0), history=history)
    assert len(history) == CFG.epochs * len(train) and all(np.isfinite(history))   # one loss per optimizer step
    assert np.mean(history[-10:]) < 0.5 * np.mean(history[:10])          # it is learning, and the log shows it
    s = train[0]
    with torch.no_grad():
        pred = m(norm.tokens(s.tok)[None], norm.image(s.img)[None])[0, 0] > 0
    truth = s.road
    assert (pred == truth).float().mean() > 0.9
    # history is optional: leaving it out must not change what is returned
    out = rd.fit_decoder(rd.RoadDecoder(6, P, width=16, spec_width=8), train, norm,
                         rd.DecoderConfig(width=16, epochs=1), np.random.default_rng(0))
    assert isinstance(out, rd.RoadDecoder) and not out.training


def test_fit_decoder_scores_the_validation_scene_every_val_every_steps_without_changing_training():
    torch.manual_seed(0)
    a, b, c = (rd.DeviceScene(s, CPU) for s in scenes3())
    train, norm = [a, b], rd.Norm.from_scenes([a, b], CPU)
    cfg = rd.DecoderConfig(width=16, spec_width=8, epochs=10, lr=5e-3, val_every=4)      # 20 steps -> 5 val points

    def run(val):
        torch.manual_seed(1)
        hist, vhist = [], []
        rd.fit_decoder(rd.RoadDecoder(6, P, width=16, spec_width=8), train, norm, cfg,
                       np.random.default_rng(0), history=hist, val=val, val_history=vhist)
        return hist, vhist

    hist, vhist = run(c)
    assert len(vhist) == 20 // 4 and all(np.isfinite(vhist)) and all(v > 0 for v in vhist)
    assert vhist[-1] < vhist[0]                                      # the validation loss falls as the decoder learns
    hist_off, vhist_off = run(None)
    assert vhist_off == [] and hist_off == hist                      # watching the validation scene changes nothing
    off = rd.DecoderConfig(width=16, spec_width=8, epochs=10, val_every=0)
    v0 = []
    rd.fit_decoder(rd.RoadDecoder(6, P, width=16, spec_width=8), train, norm, off, np.random.default_rng(0),
                   val=c, val_history=v0)
    assert v0 == []                                                  # val_every = 0 turns it off


def test_loso_folds_records_the_validation_curve_with_its_spacing():
    cfg = rd.DecoderConfig(width=8, spec_width=4, epochs=4, val_every=2)
    res = next(rd.loso_folds(scenes3(), cfg, CPU))
    assert res["rec"]["val_every"] == 2 and len(res["rec"]["val_loss_curve"]) == len(res["rec"]["loss_curve"]) // 2


def test_fit_decoder_loss_ignores_unlabeled_pixels():
    # One scene whose RIGHT third is unlabeled AND contradicts the rest (bright but "not road" if it were
    # labeled). If the loss counted GT-0 pixels as not-road it could not fit the bright stripe.
    s = make_scene("A", 1, grid=(4, 6), unlabeled_cols=14)
    s.gt[:, 28:] = 0
    train = [rd.DeviceScene(s, CPU), rd.DeviceScene(make_scene("B", 4, seed=9), CPU)]
    norm = rd.Norm.from_scenes(train, CPU)
    m = rd.RoadDecoder(6, P, width=16, spec_width=8)
    rd.fit_decoder(m, train, norm, CFG, np.random.default_rng(1))
    d = train[1]
    with torch.no_grad():
        pred = m(norm.tokens(d.tok)[None], norm.image(d.img)[None])[0, 0] > 0
    assert (pred == d.road).float().mean() > 0.9


def test_fit_decoder_needs_a_train_scene():
    try:
        rd.fit_decoder(rd.RoadDecoder(6, P, width=16), [], None, CFG, np.random.default_rng(0))
    except ValueError as e:
        assert "train scene" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_every_train_scene_is_one_optimizer_step_per_epoch_and_none_is_skipped():
    # Whole-scene training: instrument the model so each forward pass records which scene it was given.
    seen = []

    class Spy(rd.RoadDecoder):
        def forward(self, tokens, image):
            seen.append((tuple(tokens.shape[-2:]), float(image.sum())))
            return super().forward(tokens, image)

    train = [rd.DeviceScene(s, CPU) for s in scenes3()]                      # three DIFFERENT scenes
    norm = rd.Norm.from_scenes(train, CPU)
    cfg = rd.DecoderConfig(width=8, spec_width=4, epochs=4)
    hist = []
    rd.fit_decoder(Spy(6, P, width=8, spec_width=4), train, norm, cfg, np.random.default_rng(3), history=hist)
    assert len(seen) == 4 * 3 == len(hist)                                   # epochs x scenes optimizer steps
    sig = lambda d: (tuple(d.tok.shape[-2:]), float(norm.image(d.img)[None].sum()))   # noqa: E731
    expected = sorted(sig(d) for d in train)
    for e in range(4):                                                       # each epoch: every scene exactly once
        assert sorted(seen[e * 3:(e + 1) * 3]) == expected, f"epoch {e} did not visit each scene once"
    orders = {tuple(seen[e * 3:(e + 1) * 3]) for e in range(4)}
    assert len(orders) > 1                                                   # the visiting order is reshuffled


def test_the_recorded_loss_is_the_weighted_bce_over_exactly_the_labeled_pixels_of_the_whole_scene():
    # Run ONE real fit_decoder step with lr = 0 on a single scene. The weights cannot change, so the loss it
    # records must equal the weighted BCE computed by hand on the untouched model, over labeled pixels only.
    import torch.nn.functional as F
    torch.manual_seed(0)
    d = rd.DeviceScene(make_scene("A", 1, grid=(3, 4), unlabeled_cols=7), CPU)       # has unlabeled pixels
    assert 0 < d.lab.sum() < d.lab.numel()
    norm = rd.Norm.from_scenes([d], CPU)
    m = rd.RoadDecoder(6, P, width=8, spec_width=4)
    with torch.no_grad():                                                     # same mode fit_decoder uses (train)
        m.train()
        logits = m(norm.tokens(d.tok)[None], norm.image(d.img)[None])[0, 0]
    pw = torch.tensor(min(max((d.n_lab - d.n_road) / max(d.n_road, 1), 1.0), 10.0))
    per_px = F.binary_cross_entropy_with_logits(logits, d.road.float(), pos_weight=pw, reduction="none")
    want = float(per_px[d.lab].mean())                                       # labeled pixels only
    counting_unlabeled = float(per_px.mean())
    assert abs(want - counting_unlabeled) > 1e-3                             # the two readings really differ here
    torch.manual_seed(0)
    m2 = rd.RoadDecoder(6, P, width=8, spec_width=4)                         # identical weights (same seed + shapes)
    m2.load_state_dict(m.state_dict())
    hist = []
    rd.fit_decoder(m2, [d], norm, rd.DecoderConfig(width=8, epochs=1, lr=0.0, weight_decay=0.0),
                   np.random.default_rng(0), history=hist)
    assert len(hist) == 1 and abs(hist[0] - want) < 1e-4, (hist[0], want, counting_unlabeled)


# --------------------------------------------------------------------------- #
# Leave-one-scene-out
# --------------------------------------------------------------------------- #
def test_loso_makes_one_fold_per_scene_each_trained_without_its_own_scene():
    scenes = scenes3()
    results = list(rd.loso_folds(scenes, CFG, CPU))
    assert [r["scene"] for r in results] == ["A", "B", "C"]
    for n, r in enumerate(results, start=1):
        rec = r["rec"]
        assert rec["fold"] == n and rec["held_out"] == r["scene"]
        assert r["scene"] not in rec["train_scenes"] and len(rec["train_scenes"]) == 2
        assert sorted(rec["train_scenes"] + [r["scene"]]) == ["A", "B", "C"]
        assert len(rec["loss_curve"]) == CFG.epochs * 2 and rec["skipped"] is None      # 2 train scenes per fold
        held = next(s for s in scenes if s.name == r["scene"])
        assert rec["test_px"] == int((held.gt > 0).sum())                  # scored on the WHOLE validation scene
        assert rec["train_px"] == sum(int((s.gt > 0).sum()) for s in scenes if s.name != r["scene"])
        assert r["cm"].sum() == rec["test_px"] == int(r["scored_px"].sum())
        assert r["pred_px"].shape == held.gt.shape and set(np.unique(r["pred_px"])) <= {0, 1}
        assert rec["oa"] > 0.9, (r["scene"], rec["oa"])                    # bright stripe = road in every scene


def test_loso_never_trains_on_the_held_out_scenes_labels():
    # Scene C's labels say the OPPOSITE of A, B and D (road = the dark part). As the validation scene, C is scored by a
    # decoder that only ever saw "bright = road", so it must get C mostly WRONG. Had C's own labels leaked
    # into training, the decoder could fit them and C's accuracy would be high.
    scenes = [make_scene("A", 1, seed=1), make_scene("B", 5, seed=2), make_scene("D", 2, seed=4),
              make_scene("C", 3, seed=3, invert=True)]
    by = {r["scene"]: r["rec"] for r in rd.loso_folds(scenes, CFG, CPU)}
    assert by["C"]["oa"] < 0.2, by["C"]["oa"]
    assert by["A"]["oa"] > by["C"]["oa"] + 0.3                              # the consistent scenes do far better


def test_loso_scores_each_scene_against_its_own_road_class_id():
    results = {r["scene"]: r for r in rd.loso_folds(scenes3(), CFG, CPU)}
    assert [results[n]["rec"]["road_class"] for n in "ABC"] == [1, 5, 3]
    for n, cls in zip("ABC", (1, 5, 3)):
        s = next(s for s in scenes3() if s.name == n)
        support = results[n]["cm"].sum(axis=1)                            # [not road, road] labeled pixels
        assert support[1] == int((s.gt == cls).sum()) and support[0] == int(((s.gt > 0) & (s.gt != cls)).sum())


def test_loso_is_a_generator_so_a_long_run_keeps_its_finished_folds():
    gen = rd.loso_folds(scenes3(), CFG, CPU)
    first = next(gen)                                                      # only fold 1 has been trained so far
    assert first["scene"] == "A" and first["rec"]["fold"] == 1
    gen.close()


def test_a_fold_is_skipped_when_the_other_scenes_have_no_road_or_the_scene_has_no_labels():
    a, b = make_scene("A", 1, seed=1), make_scene("B", 5, seed=2)
    b.gt[b.gt == 5] = 6                                                    # B now has no road pixel at all
    res = {r["scene"]: r for r in rd.loso_folds([a, b], CFG, CPU)}
    assert res["A"]["rec"]["skipped"] and "fewer than 2 classes" in res["A"]["rec"]["skipped"]
    assert res["A"]["cm"] is None and res["A"]["rec"]["loss_curve"] is None and res["A"]["rec"]["oa"] is None
    assert res["B"]["rec"]["skipped"] is None                              # B is scored (A has road AND not-road)
    c = make_scene("C", 3, seed=3)
    c.gt[:] = 0                                                            # C is entirely unlabeled
    res = {r["scene"]: r for r in rd.loso_folds([a, make_scene("B", 5, seed=2), c], CFG, CPU)}
    assert res["C"]["rec"]["skipped"] == "no labeled test pixels"
    assert res["A"]["rec"]["train_scenes"] == ["B"]                        # an all-unlabeled scene is not trained on


def test_loso_refuses_bad_scene_lists():
    a, b = make_scene("A", 1), make_scene("B", 5)
    for bad, word in (([a], "at least 2"), ([a, make_scene("A", 5)], "unique")):
        try:
            list(rd.loso_folds(bad, CFG, CPU))
        except ValueError as e:
            assert word in str(e), (word, str(e))
        else:
            raise AssertionError(f"expected ValueError ({word})")
    odd = rd.SceneData("C", 3, make_scene("C", 3).tokens[:, :4], b.image[:28, :28], make_scene("C", 3).gt,
                       (4, 4), P)                                          # a different embedding width
    try:
        list(rd.loso_folds([a, odd], CFG, CPU))
    except ValueError as e:
        assert "embedding width" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_fold_summary_has_the_metrics_json_layout_for_one_held_out_scene():
    res = next(iter(rd.loso_folds(scenes3(), CFG, CPU)))
    s = rd.fold_summary(res, CFG, in_dim=6, patch=P)
    assert s["classifier"] == "road" and s["metric_unit"] == "pixel" and s["class_ids"] == [0, 1]
    assert s["evaluation"] == "leave-one-scene-out" and s["road_class"] == 1
    assert s["n_folds"] == s["n_folds_scored"] == 1 and s["oa_std"] is None      # one scene = one fold = no spread
    assert s["split"]["held_out"] == "A" and s["split"]["train_scenes"] == ["B", "C"]
    assert s["n_scored_px"] == s["n_scored_tiles"] == int(res["cm"].sum())
    assert s["road_decoder"]["upsample_factors"] == [7] and s["road_decoder"]["in_dim"] == 6
    assert s["road_decoder"]["params"] == res["n_params"] > 0
    assert len(s["per_fold"][0]["loss_curve"]) == CFG.epochs * 2                 # the curve travels with the record
    assert s["class_support"] == res["cm"].sum(axis=1).tolist()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
