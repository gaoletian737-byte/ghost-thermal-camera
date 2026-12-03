"""Smoke test: a tiny seance runs on CPU, loss goes down, nothing breaks."""
import threading

import numpy as np
import torch

from app import data, optics
from app.dip import SeanceConfig, run_seance


def _setup(n=32):
    X = data.synthetic_cube((n, n, 12))
    Phi = optics.make_mask(n, n, 12, seed=100)
    return X, Phi, optics.forward(X, Phi)


def test_loss_goes_down_and_output_is_valid():
    X, Phi, Y = _setup()
    seen = []
    res = run_seance(Phi, Y, SeanceConfig(iterations=30, report_every=5),
                     on_progress=lambda info, Xh: seen.append(info), device=torch.device("cpu"))
    assert res.error is None and not res.cancelled
    assert res.Xhat.shape == X.shape and np.all(res.Xhat >= 0)
    assert len(seen) >= 6
    assert seen[-1]["total"] < seen[0]["total"]
    assert res.best_loss <= min(s["total"] for s in seen) + 1e-9


def test_cancel_stops_immediately():
    _, Phi, Y = _setup()
    ev = threading.Event()
    ev.set()
    res = run_seance(Phi, Y, SeanceConfig(iterations=1000), cancel_event=ev, device=torch.device("cpu"))
    assert res.cancelled and res.iterations_run <= 1
