"""Extract partition-specific EEG features and fit visual ridge probes on familiar films."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from transformers import AutoModel

from .audit import write_rows
from .cache import env_path, file_hash, model_cache_dir, new_directory, read_rows
from .partition import normalize_window

MODEL = "brain-bzh/reve-base"
REV = "33841986f6cc1438d9dcdbca5a2137d60f6007d9"
TARGETS = ("luminance", "contrast", "motion")
ALPHAS = (0.1, 1, 10, 100, 1000, 10000)


def input_hashes(base: Path, split: Path) -> dict:
    """Identify the base cache, partition, and fitted EEG transform."""
    hashes = {
        p.name: file_hash(p)
        for p in (base / "cache.json", *(split / n for n in ("split.json", "train_stats.npz", "assignments.csv")))
    }
    if hashes["cache.json"] != json.loads((split / "split.json").read_text())["cache_sha256"]:
        raise ValueError("Partition and cache do not match")
    return hashes


def extract(base: Path, split: Path, output: Path, device: str, batch_size: int) -> None:
    """Save matched train and validation features in assignment order, without opening test signals."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    hashes = input_hashes(base, split)
    records = {r["recording_id"]: r for r in read_rows(base / "recordings.csv")}
    moments = {r["moment_id"]: r for r in read_rows(base / "moments.csv")}
    rows = []
    for assignment in read_rows(split / "assignments.csv"):
        if assignment["role"] not in ("train", "val"):
            continue
        r = records[assignment["recording_id"]]
        m = moments[assignment["moment_id"]]
        rows.append(
            dict(
                **assignment,
                participant=r["participant"],
                film=m["film"],
                anchor=int(m["anchor"]),
                **{k: float(m[k]) for k in TARGETS},
            )
        )
    with np.load(split / "train_stats.npz") as stats:
        mean, std = stats["mean_uv"], stats["std_uv"]
    pos = torch.from_numpy(np.load(base / "positions.npy")).to(device)
    with new_directory(output) as work, torch.inference_mode():
        pretrained = AutoModel.from_pretrained(
            MODEL, revision=REV, code_revision=REV, cache_dir=model_cache_dir(), trust_remote_code=True
        )
        torch.manual_seed(42)
        random = type(pretrained)(pretrained.config)
        models = [m.eval().requires_grad_(False).to(device) for m in (pretrained, random)]
        features = {name: np.empty((len(rows), 512), np.float32) for name in ("pretrained", "random", "binned")}
        previous, signal = None, None
        for start in range(0, len(rows), batch_size):
            windows = []
            for r in rows[start : start + batch_size]:
                key = r["recording_id"]
                if key != previous:
                    signal = np.load(base / records[key]["eeg_path"], mmap_mode="r")
                    previous = key
                offset = 400 * r["anchor"]
                windows.append(normalize_window(signal[:, offset : offset + 400], mean, std)[0])
            eeg = torch.from_numpy(np.stack(windows)).to(device)
            section = slice(start, start + len(windows))
            features["binned"][section] = np.asarray(windows).reshape(-1, 64, 8, 50).mean(axis=-1).reshape(-1, 512)
            for name, model in zip(("pretrained", "random"), models, strict=True):
                tokens = model(eeg, pos.expand(len(windows), -1, -1))
                if tokens.shape != (len(windows), 64, 2, 512):
                    raise ValueError(f"Unexpected REVE output shape {tokens.shape}")
                features[name][section] = tokens.mean(dim=(1, 2)).cpu().numpy()
        for name, values in features.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {name} features")
            np.save(work / f"{name}.npy", values)
        write_rows(work / "rows.csv", rows)
        (work / "metadata.json").write_text(
            json.dumps(
                dict(
                    inputs=hashes,
                    revision=REV,
                    random_seed=42,
                    transform="stage1 clip and within-window z-score; mean channel/patch pooling",
                ),
                indent=2,
            )
        )


def correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute columnwise Pearson r, returning NaN for undefined correlations."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    denom = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    return np.divide((x * y).sum(axis=0), denom, out=np.full_like(denom, np.nan, dtype=float), where=denom > 0)


def ridge_grid(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> list[np.ndarray]:
    """Fit standardized-input ridge with unpenalized intercept and predict validation rows."""
    xt = x[train].astype(float)
    mean, std = xt.mean(axis=0), xt.std(axis=0)
    std[std < 1e-10] = 1
    xt = (xt - mean) / std
    val = (x[~train] - mean) / std
    target = y[train].mean(axis=0)
    d, v = eigh(xt.T @ xt)
    rhs = v.T @ (xt.T @ (y[train] - target))
    proj = val @ v
    return [proj @ (rhs / (np.maximum(d, 0)[:, None] + alpha)) + target for alpha in ALPHAS]


def analyze(base: Path, split: Path, features: Path, output: Path) -> None:
    """Score paired validation recordings and compare pretrained features with controls."""
    import matplotlib.pyplot as plt

    metadata = json.loads((features / "metadata.json").read_text())
    if metadata["inputs"] != input_hashes(base, split) or metadata["revision"] != REV:
        raise ValueError("Features belong to another cache, split, or encoder")
    rows = read_rows(features / "rows.csv")
    train = np.array([r["role"] == "train" for r in rows])
    val = [r for r in rows if r["role"] == "val"]
    groups = defaultdict(list)
    for i, r in enumerate(val):
        groups[(r["participant"], r["film"], r["group"])].append(i)
    y = np.array([[float(r[k]) for k in TARGETS] for r in rows])
    validation_targets = y[~train]
    timelines = defaultdict(list)
    for m in read_rows(base / "moments.csv"):
        timelines[m["film"]].append(m)
    rng = np.random.default_rng(42)
    shifted = {}
    for timeline in timelines.values():
        timeline.sort(key=lambda m: int(m["anchor"]))
        offset = rng.integers(len(timeline) // 4, 3 * len(timeline) // 4 + 1)
        for i, m in enumerate(timeline):
            shifted[m["moment_id"]] = [float(timeline[(i + offset) % len(timeline)][k]) for k in TARGETS]
    null_y = np.array([shifted[r["moment_id"]] for r in val])
    scores, summary, comparisons = [], [], []
    with new_directory(output) as work:
        for name in ("pretrained", "random", "binned", "time"):
            if name == "time":
                t = np.array([(int(r["anchor"]) + 0.5) / len(timelines[r["film"]]) for r in rows])
                x = np.column_stack((t, t**2, t**3))
            else:
                x = np.load(features / f"{name}.npy", mmap_mode="r")
            predictions = ridge_grid(x, y, train)
            grid = np.array(
                [[correlations(p[idx], validation_targets[idx]) for idx in groups.values()] for p in predictions]
            )
            # Each film receives equal weight, including when viewer coverage differs.
            films = np.array([key[1] for key in groups])
            means = np.nanmean([np.nanmean(grid[:, films == film], axis=1) for film in np.unique(films)], axis=0)
            for j, target in enumerate(TARGETS):
                if not np.isfinite(means[:, j]).any():
                    raise ValueError(f"No defined validation correlations for {name}, {target}")
                best = np.nanargmax(means[:, j])
                summary.append(dict(model=name, target=target, alpha=ALPHAS[best], validation_r=means[best, j]))
                for (person, film, group), idx in groups.items():
                    pred = predictions[best][idx, j]
                    scores.append(
                        dict(
                            model=name,
                            target=target,
                            participant=person,
                            film=film,
                            group=group,
                            windows=len(idx),
                            r=correlations(pred, validation_targets[idx, j]).item(),
                            shifted_r=correlations(pred, null_y[idx, j]).item(),
                        )
                    )
        for target in TARGETS:
            by_model = {
                name: [r for r in scores if r["target"] == target and r["model"] == name]
                for name in ("pretrained", "random", "binned", "time")
            }
            ref = by_model["pretrained"]
            units = sorted({r["group"] for r in ref})
            film_ids = sorted({r["film"] for r in ref})
            for name in ("random", "binned", "time", "shifted"):
                sums = np.zeros((len(units), len(film_ids)))
                counts = np.zeros_like(sums)
                for i, r in enumerate(ref):
                    other = r["shifted_r"] if name == "shifted" else by_model[name][i]["r"]
                    diff = r["r"] - other
                    if np.isfinite(diff):
                        key = units.index(r["group"]), film_ids.index(r["film"])
                        sums[key] += diff
                        counts[key] += 1
                draws = np.random.default_rng(42).integers(len(units), size=(2000, len(units)))
                n = counts[draws].sum(axis=1)
                boot = np.nanmean(
                    np.divide(sums[draws].sum(axis=1), n, out=np.full_like(n, np.nan), where=n > 0), axis=1
                )
                low, high = np.nanpercentile(boot, [2.5, 97.5])
                comparisons.append(
                    dict(
                        target=target,
                        baseline=name,
                        delta_r=np.nanmean(
                            np.divide(
                                sums.sum(0), counts.sum(0), out=np.full(len(film_ids), np.nan), where=counts.sum(0) > 0
                            )
                        ),
                        low=low,
                        high=high,
                    )
                )
        write_rows(work / "scores.csv", scores)
        write_rows(work / "summary.csv", summary)
        write_rows(work / "paired_differences.csv", comparisons)
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, name in enumerate(("pretrained", "random", "binned", "time")):
            ax.bar(
                np.arange(3) + (i - 1.5) * 0.2,
                [r["validation_r"] for r in summary if r["model"] == name],
                0.19,
                label=name,
            )
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set(xticks=range(3), xticklabels=TARGETS, ylabel="Validation Pearson r")
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(work / "probe.png", dpi=160)
        plt.close(fig)


def main() -> None:
    """Run one Stage 2 step using the selected Stage 1 partition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "ridge", "isc"))
    parser.add_argument("--split", default="seed-42")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    root = env_path("STAGE1_DIR", "data/stage1")
    out = root / "stage2" / args.split
    base, split, features = root / "base", root / "splits" / args.split, out / "features"
    if args.step == "extract":
        extract(base, split, features, args.device, args.batch_size)
    elif args.step == "ridge":
        analyze(base, split, features, out / "ridge")
    else:
        from .similarity import compare

        compare(base, split, features, out / "isc")


if __name__ == "__main__":
    main()
