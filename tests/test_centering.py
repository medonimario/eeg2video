"""Verify held-out movie calibration and the matched frozen-head ablation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from eeg2video.cache import read_rows
from eeg2video.centering import center_viewers, run
from eeg2video.retrieval import run_milestone
from tests.test_retrieval import make_fixture


def test_calibration_scope() -> None:
    """Unequal film lengths, another viewer and another role must give the specified calibration means."""
    rows = [
        dict(role=role, participant=p, film=f)
        for role in ("train", "val")
        for p in ("a", "b")
        for f in ("3", "4", "4", "5")
    ]
    x = np.tile([1.0, 4.0, 6.0, 20.0], 4) + np.repeat([0.0, 50.0, 100.0, 150.0], 4)
    centered, audit = center_viewers(x[:, None], rows)
    np.testing.assert_allclose(centered.ravel(), np.tile([-9.0, -6.5, -4.5, 20.0 - 11.0 / 3], 4))
    assert audit[0]["calibration_films"] == "4 5" and audit[0]["calibration_windows"] == 3
    with pytest.raises(ValueError, match="No other-film"):
        center_viewers(x[:1, None], rows[:1])


def test_matched_ablation(tmp_path: Path) -> None:
    """Exercise the reference checkpoint, query pairing, training and portable report."""
    make_fixture(tmp_path)
    args = argparse.Namespace(
        run="original", split="seed-42", device="cpu", seed=43, steps=3, batch_size=8, eval_every=1
    )
    baseline = run_milestone(tmp_path, args)
    report = run(tmp_path, "seed-42", "original", "centered", "cpu")
    assert json.loads((report / "config.json").read_text())["seed"] == 43
    rows = read_rows(report / "query_ranks.csv")
    assert len(rows) == 32 and {r["participant"] for r in rows} == {"c"}
    assert [r["uncentered_rank"] for r in rows] == [
        r["rank"] for r in read_rows(baseline / "query_ranks.csv") if r["model"] == "aligned"
    ]
    assert len(read_rows(report / "per_film.csv")) == 4
    assert (report / "learning_curves.png").is_file()
