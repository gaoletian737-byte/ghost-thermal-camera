"""Correctness properties 1-8 from design.md."""
import math

import numpy as np
import torch
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

from app import data, metrics, optics, render
from app.dip import DIPUNet

small = st.integers(min_value=1, max_value=12)
finite = st.floats(-10, 10, allow_nan=False, width=32)


@settings(max_examples=40, deadline=None)
@given(h=small, w=small, c=small, seed=st.integers(0, 2**31), a=finite, b=finite)
def test_1_linearity(h, w, c, seed, a, b):
    rng = np.random.default_rng(seed)
    X1 = rng.random((h, w, c), dtype=np.float32)
    X2 = rng.random((h, w, c), dtype=np.float32)
    Phi = optics.make_mask(h, w, c, seed)
    lhs = optics.forward(a * X1 + b * X2, Phi)
    rhs = a * optics.forward(X1, Phi) + b * optics.forward(X2, Phi)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-4, atol=1e-3)


@settings(max_examples=40, deadline=None)
@given(h=small, w=small, c=small)
def test_2_forward_shape(h, w, c):
    Y = optics.forward(np.ones((h, w, c), np.float32), optics.make_mask(h, w, c, 0))
    assert Y.shape == (h, w) and Y.dtype == np.float32


@settings(max_examples=40, deadline=None)
@given(h=small, w=small, c=small, seed=st.integers(0, 2**31))
def test_3_mask_deterministic_and_in_range(h, w, c, seed):
    a, b = optics.make_mask(h, w, c, seed), optics.make_mask(h, w, c, seed)
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() < 1.0


@settings(max_examples=30, deadline=None)
@given(h=small, w=small, c=small, seed=st.integers(0, 2**31))
def test_4_torch_matches_numpy(h, w, c, seed):
    X = np.random.default_rng(seed).random((h, w, c), dtype=np.float32)
    Phi = optics.make_mask(h, w, c, seed)
    to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
    Yt = optics.forward_t(to_t(X), to_t(Phi))[0, 0].numpy()
    np.testing.assert_allclose(Yt, optics.forward(X, Phi), rtol=1e-5, atol=1e-5)


# Hypothesis found that side 4 fails: after two poolings the bottleneck is 1 px and
# reflect padding needs 2. So the property holds for multiples of 4 that are >= 8.
sides = st.sampled_from([8, 12, 16, 20, 36])


@settings(max_examples=12, deadline=None)
@given(h=sides, w=sides, scale=st.floats(-100, 100, allow_nan=False))
def test_5_and_8_unet_nonnegative_and_shape(h, w, scale):
    torch.manual_seed(0)
    net = DIPUNet(4, 12)
    out = net(scale * torch.randn(1, 4, h, w))
    assert out.shape == (1, 12, h, w)
    assert torch.all(out >= 0)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float32, st.tuples(st.integers(1, 20), st.integers(1, 20)),
              elements=st.floats(-1e6, 1e6, allow_nan=False, width=32)))
def test_6_stretch_range(band):
    out = render.stretch(band)
    assert out.dtype == np.uint8 and out.shape == band.shape


def test_6_stretch_constant_band():
    assert not render.stretch(np.full((5, 5), 3.0, np.float32)).any()


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**31))
def test_7_metric_sanity(seed):
    X = np.random.default_rng(seed).random((16, 16, 3)).astype(np.float32) + 0.1
    assert math.isinf(metrics.psnr(X, X))
    assert metrics.ssim(X, X) == 1.0


def test_crop_rules():
    shape = (64, 64, 12)
    data.check_crop(shape, (0, 0, 32, 32))
    for bad in [(0, 0, 30, 32), (0, 0, 8, 8), (40, 0, 32, 32), (-1, 0, 32, 32)]:
        try:
            data.check_crop(shape, bad)
        except ValueError:
            continue
        raise AssertionError(f"crop {bad} should be refused")


def test_synthetic_cube_is_positive_and_12_bands():
    X = data.synthetic_cube((32, 32, 12))
    assert X.shape == (32, 32, 12) and X.min() > 0
