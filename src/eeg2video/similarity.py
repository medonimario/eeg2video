"""Compare windowed intersubject correlations and centered REVE embedding similarities."""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

from .audit import write_rows
from .cache import new_directory, read_rows
from .probe import REV, correlations, input_hashes


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Normalize nonconstant vectors, preserving undefined zero-norm vectors as NaN."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.full_like(x, np.nan), where=norm > 0)


def fit_components(within: np.ndarray, between: np.ndarray) -> np.ndarray:
    """Solve pooled CorrCA with 10% shrinkage of within-viewer covariance."""
    regularized = 0.9 * within + 0.1 * np.eye(len(within)) * np.trace(within) / len(within)
    _, vectors = eigh(between, regularized)
    return vectors[:, -3:][:, ::-1]


def compare(base: Path, split: Path, features: Path, output: Path) -> None:
    """Fit spatial filters on training groups and compare two synchronized validation time series."""
    meta = json.loads((features / "metadata.json").read_text())
    if meta["inputs"] != input_hashes(base, split) or meta["revision"] != REV:
        raise ValueError("Incompatible embeddings")
    records = {r["recording_id"]: r for r in read_rows(base / "recordings.csv")}
    rows = read_rows(features / "rows.csv")
    embeds = np.load(features / "pretrained.npy").astype(float)
    people = defaultdict(list)
    windows = defaultdict(list)
    for i, r in enumerate(rows):
        if r["role"] == "val":
            people[r["participant"]].append(i)
        windows[(r["role"], int(r["film"]), int(r["anchor"]))].append(i)
    for indices in people.values():
        embeds[indices] = unit_rows(embeds[indices] - embeds[indices].mean(axis=0))

    @lru_cache(maxsize=96)
    def signal(key: str) -> np.ndarray:
        """Map one recording, bounding the number of open files."""
        return np.load(base / records[key]["eeg_path"], mmap_mode="r")

    lengths = Counter(int(m["film"]) for m in read_rows(base / "moments.csv"))
    within, between = np.zeros((64, 64)), np.zeros((64, 64))
    curves = []
    filters = None
    for (role, film, anchor), indices in sorted(windows.items()):
        n = len(indices)
        if n < 2:
            continue
        x = np.stack([signal(rows[i]["recording_id"])[:, anchor * 400 : (anchor + 1) * 400] for i in indices]).astype(
            float
        )
        x -= x.mean(axis=-1, keepdims=True)
        if role == "train":
            pooled = x.transpose(1, 0, 2).reshape(64, -1)
            auto = pooled @ pooled.T
            total = x.sum(axis=0)
            within += (n - 1) * auto
            between += total @ total.T - auto
        elif role == "val":
            if filters is None:
                filters = fit_components(within, between)
            signals_rc = unit_rows(filters.T @ x)
            first, second = np.triu_indices(n, 1)
            cosines = np.sum(embeds[np.asarray(indices)[first]] * embeds[np.asarray(indices)[second]], axis=1)
            pair_r = (signals_rc[first] * signals_rc[second]).sum(axis=-1)
            keep = np.isfinite(cosines) & np.isfinite(pair_r).all(axis=1)
            if keep.any():
                curves.append(
                    dict(
                        film=film,
                        start_s=2 * anchor,
                        viewers=n,
                        pairs=int(keep.sum()),
                        cosine=cosines[keep].mean(),
                        **{f"rc{k + 1}": v for k, v in enumerate(pair_r[keep].mean(axis=0))},
                    )
                )
    if not curves:
        raise ValueError("No validation moments with at least two usable viewers")
    films = sorted({r["film"] for r in curves})
    summary = []
    with new_directory(output) as work:
        fig, axes = plt.subplots(len(films), 1, figsize=(10, 2.4 * len(films)), squeeze=False, layout="constrained")
        for film, ax in zip(films, axes[:, 0], strict=True):
            part = [r for r in curves if r["film"] == film]
            length = lengths[film]
            tracks = np.full((length, 4), np.nan)
            for r in part:
                tracks[r["start_s"] // 2] = [r[k] for k in ("cosine", "rc1", "rc2", "rc3")]
            valid = np.isfinite(tracks).all(axis=1)
            for k in range(1, 4):
                obs = correlations(tracks[valid, 0], tracks[valid, k])
                null = []
                for lag in range(1, length):
                    shifted = np.roll(tracks[:, 0], lag)
                    ok = np.isfinite(shifted) & np.isfinite(tracks[:, k])
                    if ok.sum() >= max(3, 0.8 * valid.sum()):
                        null.append(correlations(shifted[ok], tracks[ok, k]))
                null = np.asarray(null)
                null = null[np.isfinite(null)]
                summary.append(
                    dict(
                        film=film,
                        component=k,
                        moments=int(valid.sum()),
                        pearson_r=float(obs),
                        circular_p=(1 + sum(null >= obs)) / (1 + len(null))
                        if np.isfinite(obs) and len(null)
                        else np.nan,
                    )
                )
            for col, label in enumerate(("REVE cosine", "CorrCA component 1")):
                curve = tracks[:, col]
                sd = np.nanstd(curve)
                if sd > 0:
                    ax.plot(np.arange(length) * 2, (curve - np.nanmean(curve)) / sd, label=label)
            ax.set(title=f"Film {film}", ylabel="Within-film z-score")
        axes[0, 0].legend()
        axes[-1, 0].set_xlabel("Movie time (seconds)")
        fig.savefig(work / "isc.png", dpi=150)
        plt.close(fig)
        np.save(work / "spatial_filters.npy", filters)
        write_rows(work / "windows.csv", curves)
        write_rows(work / "agreement.csv", summary)
