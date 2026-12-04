"""Apply other-film viewer centering at inference to one fixed Tier A checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from .audit import write_rows
from .cache import env_path, file_hash, model_cache_dir, new_directory, read_rows
from .centering import center_viewers, compare
from .finetune import encode_batch, load_windows
from .probe import MODEL, REV
from .retrieval import Data, Heads, evaluate, head_scores, selected_checkpoint


def check_reference(data: Data, report: Path, results: dict) -> dict:
    """Match replayed ranks to original Tier A queries and count numerical disagreements."""
    original = {}
    fields = ("gallery", "participant", "group", "film", "moment_id")
    for row in read_rows(report / "query_ranks.csv"):
        key = tuple(row[k] for k in fields)
        if key in original:
            raise ValueError(f"Duplicate reference query {key}")
        original[key] = row
    checks = {}
    for kind, values in results.items():
        counts = dict(queries=0, rank_changes=0, top1_changes=0, top5_changes=0)
        for gallery, result in zip(data.galleries["val"], values, strict=True):
            for row, rank, size in zip(gallery.rows, result["ranks"], result["sizes"], strict=True):
                key = (kind, *(row[k] for k in fields[1:]))
                reference = original.pop(key)
                if int(reference["candidates"]) != size:
                    raise ValueError(f"Changed reference gallery for {key}")
                old = int(reference["rank"])
                counts["queries"] += 1
                counts["rank_changes"] += int(rank != old)
                counts["top1_changes"] += int((rank == 1) != (old == 1))
                counts["top5_changes"] += int((rank <= 5) != (old <= 5))
        checks[kind] = counts
    if original:
        raise ValueError("Unexpected queries in the Tier A report")
    return checks


@torch.inference_mode()
def run(root: Path, split: str, tier_a: str, device: str) -> Path:
    """Score raw and calibrated validation embeddings with the same selected encoder and heads."""
    source = root / "finetune" / "tier-a" / split / tier_a
    destination = source / "inference-centering"
    with new_directory(destination) as report:
        data = Data(root, split, device)
        config, state = selected_checkpoint(source, data, tuned=True)
        if config["encoder_revision"] != REV or config["split"] != split:
            raise ValueError("Tier A encoder revision or partition differs")
        step = state["step"]
        encoder = (
            AutoModel.from_pretrained(
                MODEL, revision=REV, code_revision=REV, trust_remote_code=True, cache_dir=model_cache_dir()
            )
            .to(device)
            .eval()
        )
        encoder.load_state_dict(state["encoder"])
        heads = Heads().to(device).eval()
        heads.load_state_dict(state["heads"])
        del state
        indices = np.flatnonzero(~data.train)
        windows = load_windows(root, split, data, indices)
        positions = torch.from_numpy(np.load(root / "base/positions.npy")).to(device)
        features = torch.empty_like(data.eeg)
        microbatch = config["microbatch"]
        for start in range(0, len(indices), microbatch):
            local = np.arange(start, min(start + microbatch, len(indices)))
            features[indices[local]] = encode_batch(encoder, windows, local, positions, microbatch)
        galleries = data.galleries["val"]
        raw = head_scores(heads, features, data.video, galleries)
        baseline = {kind: evaluate(galleries, raw, kind == "quarter") for kind in ("full", "quarter")}
        replay = check_reference(data, source / "report", baseline)
        print(f"Uncentered replay versus original report: {replay}", flush=True)
        centered, audit = center_viewers(features[indices].cpu().numpy(), [data.rows[i] for i in indices])
        features[indices] = torch.from_numpy(centered).to(device)
        scores = head_scores(heads, features, data.video, galleries)
        _, intervals = compare(report, galleries, scores, raw, baseline, config["seed"])
        write_rows(report / "calibration.csv", audit)
        status = dict(
            tier_a=tier_a,
            split=split,
            training_seed=config["seed"],
            selected_step=step,
            checkpoint_sha256=file_hash(source / f"best-{step}.pt"),
            device=device,
            uncentered_replay=replay,
            paired_top1=intervals,
        )
        (report / "result.json").write_text(json.dumps(status, indent=2))
    return destination


def main() -> None:
    """Evaluate a completed Tier A checkpoint with inference-only calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier-a", default="tier-a-30546371")
    parser.add_argument("--split", default="seed-42")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(run(env_path("STAGE1_DIR", "data/stage1"), args.split, args.tier_a, args.device))


if __name__ == "__main__":
    main()
