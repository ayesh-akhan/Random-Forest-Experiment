"""Shared helpers: paths, seeds, timing, plotting. Used by both experiment scripts."""
import os, time
import numpy as np

SEED = 42                                   # one global seed -> reproducible split + models
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PLOTS = os.path.join(ROOT, "plots")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(PLOTS, exist_ok=True)

N_TREES_GRID = [1, 10, 50, 100, 300]        # values required by the exam paper


def fit_timed(model, X, y):
    """Fit `model` and return (model, wall-clock training seconds).
    time.perf_counter is a high-resolution clock; we time ONLY .fit()."""
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0
