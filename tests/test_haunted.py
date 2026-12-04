"""Haunted dataset generator: shape, determinism, physics and MASTER band levels."""
import numpy as np

from app import haunted


def test_scene_shape_and_determinism():
    a = haunted.make_scene(7, n=256)
    b = haunted.make_scene(7, n=256)
    assert a.X.shape == (256, 256, 12) and a.X.dtype == np.float32
    assert a.labels.shape == (256, 256) and a.labels.max() < len(haunted.LABELS)
    assert np.isfinite(a.X).all() and (a.X >= 0).all()
    np.testing.assert_array_equal(a.X, b.X)


def test_planck_brightness_temperature_round_trip():
    L = haunted.planck(np.array([300.0, 600.0]))
    for k in range(12):
        np.testing.assert_allclose(haunted.bt(L[:, k], k), [300.0, 600.0], rtol=1e-6)


def test_background_matches_master_band_levels():
    st = haunted.stats()
    xs = [haunted.background(256, np.random.default_rng(s))[0].reshape(-1, 12) for s in range(6)]
    x = np.concatenate(xs)
    assert np.allclose(x.mean(0), st["band_mean"], rtol=0.15)
    assert np.allclose(x.std(0), st["band_std"], rtol=0.3)


def test_fire_pixels_pass_the_fire_rule():
    rng = np.random.default_rng(0)
    X, _ = haunted.background(128, rng)
    P = haunted._Painter(X, rng)
    P.fire(64.0, 64.0)
    flagged = haunted.fire_rule(P.X)
    assert flagged.any()
    assert (P.labels[flagged] == haunted.LID["fire"]).mean() > 0.9
