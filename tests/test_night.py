"""Night scenes (app/night_scene.py) and the pass test (app/night_check.py)."""
import numpy as np
from scipy import ndimage

from app import night_check as NC
from app import night_scene as NS


def _scene():
    if not hasattr(_scene, "cache"):
        _scene.cache = NS.build(NS.FIXED)
    return _scene.cache


def test_fixed_scene_shape_labels_and_determinism():
    X, lab, inst, objs, extra = _scene()
    assert X.shape == (512, 512, 12) and X.dtype == np.float32
    assert np.isfinite(X).all() and (X > 0).all()
    for kind in ("明火", "炭火", "鬼火", "墓碑", "幽灵", "南瓜灯", "蝙蝠", "鬼屋"):
        assert (lab == NS.K[kind]).any(), kind
    X2 = NS.build(NS.FIXED)[0]
    np.testing.assert_array_equal(X, X2)


def test_two_heaps_have_the_same_broadband_but_not_the_same_colour():
    X, lab, *_ = _scene()
    c1 = ndimage.binary_erosion(lab == NC.FLAME, iterations=2)
    c2 = ndimage.binary_erosion(lab == NC.EMBER, iterations=2)
    s1, s2 = X[c1].astype(np.float64).mean(0), X[c2].astype(np.float64).mean(0)
    assert abs(s1.sum() / s2.sum() - 1) < 1e-3          # one broadband camera cannot tell them apart
    ratio = s1 / s2
    assert ratio[6] > 1.15 and ratio[10] < 0.85         # 4.18 um bump of the flame, embers brighter at 4.97 um


def test_ghost_fire_is_invisible_in_broadband():
    p = NS.FIXED
    X = _scene()[0].astype(np.float64)
    X0 = NS.build(p, with_gas=False)[0].astype(np.float64)
    gas = NS.build(p, with_gas=False)[1] == NC.GAS
    bb = X.sum(2)[gas].mean() / X0.sum(2)[gas].mean() - 1
    b1 = X[gas, 0].mean() / X0[gas, 0].mean() - 1
    assert abs(bb) < 0.002 and b1 > 0.03                # +0.1% broadband, several % at 3.28 um


def test_truth_passes_the_pass_test():
    X, lab, inst, *_ = _scene()
    T = NC.truth_T(X, lab)
    r = NC.pass_test(X, lab, T, inst)
    assert r["PASS"], r


def test_sampled_layouts_build():
    built = 0
    for seed in range(5000, 5004):
        p = NS.sample(seed)
        if p is None:
            continue
        X, lab, *_ = NS.build(p)
        assert X.shape == (512, 512, 12) and np.isfinite(X).all()
        assert (lab == NC.FLAME).any() and (lab == NC.EMBER).any() and (lab == NC.GAS).any()
        built += 1
    assert built >= 2
