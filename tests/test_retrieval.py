"""Regression tests for the Stage 3 familiar-moment benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eeg2video.audit import write_rows
from eeg2video.cache import VISION_REV, file_hash, read_rows
from eeg2video.probe import REV, input_hashes
from eeg2video.retrieval import Heads, Sampler, lr_at, objective, run_milestone
from eeg2video.retrieval_metrics import Gallery


def test_temporal_controls_and_group_weights() -> None:
    """Check shifts, ties, equal group weights and chance with a restricted gallery."""
    rows = [
        dict(film="3", participant=p, group=g) for p, g in (("x", "solo"), ("a", "dyad"), ("b", "dyad"), ("b", "dyad"))
    ]
    truth = np.array([0, 2, 4, 6])
    g = Gallery(rows, np.arange(4), np.arange(8), truth, np.arange(8))
    np.testing.assert_allclose(g.weights, [0.5, 0.25, 0.125, 0.125])
    scores = np.zeros((4, 8))
    scores[np.arange(4), truth] = 1
    scores[np.arange(4), (truth + 2) % 8] = 2
    full = g.evaluate(scores)
    assert full["top1"] == 0 and np.all(full["ranks"] == 2)
    assert g.shifts(full["winners"], np.array([2]))[0] == 1
    restricted = g.evaluate(scores, quarter=True)
    assert restricted["top1"] == 1 and restricted["chance"] == 0.5
    assert np.array_equal(g.evaluate(np.zeros_like(scores))["ranks"], truth + 1)


def test_soft_targets_and_schedule() -> None:
    """Check both loss directions against the explicit probability-space calculation."""
    x = torch.randn(8, 512)
    v = torch.randn(8, 1408)
    logits, q = Heads()(x, v)
    torch.testing.assert_close(q.sum(1), torch.ones(8))
    expected = -(q * torch.log(logits.softmax(1)) + q.T * torch.log(logits.T.softmax(1))).sum() / 16
    torch.testing.assert_close(objective(logits, q), expected)
    assert np.isclose(lr_at(55, 4400), 1e-4) and np.isclose(lr_at(4400, 4400), 1e-6)


def make_fixture(root: Path) -> None:
    """Create a small split with learnable identity signals and unused test rows."""
    base = root / "base"
    split = root / "splits" / "seed-42"
    features = root / "stage2" / "seed-42" / "features"
    for path in (base, split, features):
        path.mkdir(parents=True)
    rng = np.random.default_rng(42)
    rows = []
    assignments = []
    moments = []
    records = []
    (base / "cache.json").write_text("{}")
    roles = {"a": "train", "b": "train", "c": "val", "d": "test"}
    np.savez(split / "train_stats.npz", mean_uv=np.zeros(64))
    (split / "split.json").write_text(
        json.dumps(
            dict(
                cache_sha256=file_hash(base / "cache.json"),
                groups=roles,
                reserved_validation_film=6,
                reserved_test_film=9,
            )
        )
    )
    eeg = []
    for film in ("3", "4"):
        visual = rng.normal(size=(8, 1408)).astype("float32")
        eeg_template = rng.normal(size=(8, 512))
        gallery = root / "vision" / f"film-{film}"
        gallery.mkdir(parents=True)
        np.save(gallery / "targets.npy", visual)
        (gallery / "model.json").write_text(
            json.dumps(
                dict(
                    revision=VISION_REV,
                    cache_sha256=file_hash(base / "cache.json"),
                    targets_sha256=file_hash(gallery / "targets.npy"),
                )
            )
        )
        keys = [f"{film}-{i}" for i in range(8)]
        write_rows(gallery / "index.csv", [dict(moment_id=k, row=i) for i, k in enumerate(keys)])
        moments.extend(dict(moment_id=k, film=film, anchor=i) for i, k in enumerate(keys))
        for person, role in roles.items():
            rec = dict(recording_id=film + person, participant=person, group=person, film=film)
            records.append(rec)
            for i, k in enumerate(keys):
                a = dict(recording_id=film + person, group=person, moment_id=k, role=role)
                assignments.append(a)
                if role != "test":
                    rows.append(dict(a, participant=person, film=film, anchor=i))
                    eeg.append(eeg_template[i] + rng.normal(size=512) * 0.01)
    write_rows(split / "assignments.csv", assignments)
    write_rows(base / "moments.csv", moments)
    write_rows(base / "recordings.csv", records)
    write_rows(features / "rows.csv", rows)
    for name in ("binned", "random", "pretrained"):
        np.save(features / f"{name}.npy", np.asarray(eeg, np.float32))
    (features / "metadata.json").write_text(json.dumps(dict(inputs=input_hashes(base, split), revision=REV)))


def test_complete_report(tmp_path: Path) -> None:
    """Exercise training, held-out scoring, baselines, logs, plots and cache isolation."""
    make_fixture(tmp_path)
    args = argparse.Namespace(run="smoke", split="seed-42", device="cpu", seed=42, steps=3, batch_size=8, eval_every=1)
    report = run_milestone(tmp_path, args)
    assert {r["participant"] for r in read_rows(report / "query_ranks.csv")} == {"c"}
    history = read_rows(report / "history.csv")
    assert len(history) == 4 and all(
        np.isfinite(float(r[f"{role}_{key}"]))
        for r in history
        for role in ("train", "val")
        for key in ("loss", "top1", "top5")
    )
    assert len(read_rows(report / "shift_draws.csv")) == 2000
    assert len(read_rows(report / "summary.csv")) == 6
    assert json.loads((report / "result.json").read_text())["selected_step"] == 3
    for name in ("learning_curves.png", "validation_by_film.png"):
        assert (report / name).read_bytes().startswith(b"\x89PNG")


def test_batches_contain_balanced_unique_targets() -> None:
    """Ensure repeated viewers of a moment never enter a batch as negatives."""
    rows = [dict(film=str(f), participant=str(p), group=str(p)) for f in range(3) for p in (1, 2) for _ in range(8)]
    truth = np.array([8 * f + i for f in range(3) for _ in (1, 2) for i in range(8)])
    galleries = [
        Gallery(rows, np.arange(16 * f, 16 * f + 16), np.arange(8 * f, 8 * f + 8), truth, np.tile(np.arange(8), 3))
        for f in range(3)
    ]
    batch = Sampler(galleries, 14, 42).draw()
    assert len(set(truth[batch])) == 14
    assert sorted(np.bincount(truth[batch] // 8)) == [4, 5, 5]
