"""Regression checks for the trainable-encoder Tier A path."""

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from eeg2video import finetune
from eeg2video.audit import write_rows
from eeg2video.cache import read_rows
from eeg2video.retrieval import Heads, objective, run_milestone
from tests.test_retrieval import make_fixture


class SmallEncoder(torch.nn.Module):
    """Small position-aware token encoder for checking gradients and recovery."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(5, 512)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Create two time tokens per electrode."""
        bins = x.reshape(len(x), 64, 2, 2, 100).mean(-1)
        return self.proj(torch.cat((bins, pos[:, :, None, :].expand(-1, -1, 2, -1)), dim=-1))


def test_microbatch_joint_gradients() -> None:
    """Compare encoder and head gradients against one unsplit contrastive batch."""
    torch.manual_seed(7)
    model, heads = SmallEncoder(), Heads().eval()
    x, v, pos = torch.randn(6, 64, 400), torch.randn(6, 1408), torch.randn(64, 3)
    params = list(model.parameters()) + list(heads.parameters())
    direct = model(x, pos.expand(6, -1, -1)).mean((1, 2))
    expected = torch.autograd.grad(objective(*heads(direct, v)), params)
    pooled = finetune.encode_batch(model, x, np.arange(6), pos, 2)
    actual = torch.autograd.grad(objective(*heads(pooled, v)), params)
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)


def test_tier_a_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Interrupt after a recovery save and compare the resumed selected weights with an uninterrupted run."""
    make_fixture(tmp_path)
    base = tmp_path / "base"
    rng = np.random.default_rng(42)
    np.save(base / "positions.npy", rng.normal(size=(64, 3)).astype("float32"))
    records = read_rows(base / "recordings.csv")
    for r in records:
        r["eeg_path"] = r["recording_id"] + ".npy"
        if r["participant"] != "d":
            np.save(base / r["eeg_path"], rng.normal(size=(64, 3200)).astype("float32"))
    write_rows(base / "recordings.csv", records)
    split = tmp_path / "splits" / "seed-42"
    np.savez(split / "train_stats.npz", mean_uv=np.zeros(64), std_uv=np.ones(64))
    import json

    from eeg2video.probe import input_hashes

    meta = tmp_path / "stage2" / "seed-42" / "features" / "metadata.json"
    values = json.loads(meta.read_text())
    values["inputs"] = input_hashes(base, split)
    meta.write_text(json.dumps(values))
    ref = argparse.Namespace(
        run="reference", split="seed-42", device="cpu", seed=42, steps=1, batch_size=4, eval_every=1
    )
    run_milestone(tmp_path, ref)

    def load(*args, **kwargs) -> SmallEncoder:
        """Load the same deterministic pretrained initialization for each run."""
        torch.manual_seed(123)
        return SmallEncoder()

    monkeypatch.setattr(finetune.AutoModel, "from_pretrained", load)
    args = argparse.Namespace(
        split="seed-42",
        device="cpu",
        seed=42,
        steps=56,
        batch_size=4,
        microbatch=2,
        reference="reference",
        backbone_lr=1e-5,
        run="continuous",
        resume=False,
    )
    first = finetune.fit(tmp_path, args)
    args.run = "interrupted"
    save = finetune.save_state

    def interrupt(path: Path, state: dict) -> None:
        """Simulate a scheduler termination after update 55 is safely committed."""
        save(path, state)
        if path.name == "latest.pt" and state["step"] == 55:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(finetune, "save_state", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        finetune.fit(tmp_path, args)
    monkeypatch.setattr(finetune, "save_state", save)
    args.resume = True
    second = finetune.fit(tmp_path, args)
    assert (first / "summary.csv").read_bytes() == (second / "summary.csv").read_bytes()
    a, b = [torch.load(p.parent / "best-56.pt", weights_only=True) for p in (first, second)]
    for key in ("encoder", "heads"):
        for name, value in a[key].items():
            torch.testing.assert_close(value, b[key][name], atol=0, rtol=0)
    assert not torch.equal(a["encoder"]["proj.weight"], load().proj.weight)
    from eeg2video.inference_centering import run

    output = run(tmp_path, "seed-42", "continuous", "cpu")
    status = json.loads((output / "result.json").read_text())
    assert status["selected_step"] == 56
    assert all(check["rank_changes"] == 0 for check in status["uncentered_replay"].values())
    assert all(
        row["role"] == "val" and row["target_film"] != row["calibration_films"]
        for row in read_rows(output / "calibration.csv")
    )
    assert len(read_rows(output / "summary.csv")) == 4
