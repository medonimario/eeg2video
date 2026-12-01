"""Numerical checks for the Stage 2 readouts."""

import numpy as np

from eeg2video.probe import ALPHAS, correlations, ridge_grid
from eeg2video.similarity import fit_components, unit_rows


def test_ridge_uses_only_training_rows() -> None:
    """Compare with a direct solve and perturb the unused validation labels."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 7))
    x[:, 0] = 5
    y = rng.normal(size=(30, 3))
    train = np.arange(30) < 20
    predicted = ridge_grid(x, y, train)
    mean, std = x[train].mean(axis=0), x[train].std(axis=0)
    std[0] = 1
    inputs = (x - mean) / std
    for alpha, values in zip(ALPHAS, predicted, strict=True):
        weights = np.linalg.solve(
            inputs[train].T @ inputs[train] + alpha * np.eye(7), inputs[train].T @ (y[train] - y[train].mean(axis=0))
        )
        np.testing.assert_allclose(values, inputs[~train] @ weights + y[train].mean(axis=0))
    y[~train] = 1e6
    np.testing.assert_allclose(ridge_grid(x, y, train), predicted)


def test_component_recovers_shared_channel() -> None:
    """The first spatial filter must recover the only channel shared between viewers."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 4, 400))
    x[:, 0] = rng.normal(size=400)
    x -= x.mean(axis=-1, keepdims=True)
    within = sum(person @ person.T for person in x)
    between = sum(a @ b.T for i, a in enumerate(x) for j, b in enumerate(x) if i != j)
    component = fit_components(7 * within, between)[:, 0]
    traces = unit_rows(component @ x)
    assert np.mean((traces[0] * traces[1:]).sum(axis=1)) > 0.95
    np.testing.assert_allclose(correlations(traces[0], traces[1]), traces[0] @ traces[1])
    assert np.isnan(correlations(np.ones(6), np.arange(6)))
