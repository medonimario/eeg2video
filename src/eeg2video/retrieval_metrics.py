"""Within-film retrieval ranks, acquisition-group weighting and temporal controls."""

from collections import Counter, defaultdict

import numpy as np


class Gallery:
    """One film's chronological gallery and its single-viewer queries in one role."""

    def __init__(
        self, rows: list[dict], indices: np.ndarray, ids: np.ndarray, truth: np.ndarray, anchors: np.ndarray
    ) -> None:
        """Prepare local target indices, time quarters and nested query weights."""
        self.rows = [rows[i] for i in indices]
        self.indices = indices
        self.ids = ids
        self.truth = np.searchsorted(ids, truth[indices])
        self.film = self.rows[0]["film"]
        self.group = np.array([r["group"] for r in self.rows])
        person = [r["participant"] for r in self.rows]
        counts = Counter(person)
        members = defaultdict(set)
        for g, p in zip(self.group, person, strict=True):
            members[g].add(p)
        self.weights = np.array([1 / (counts[p] * len(members[g]) * len(members)) for g, p in zip(self.group, person)])
        self.quarter = (4 * anchors[ids] // (anchors[ids].max() + 1)).clip(0, 3)

    def evaluate(self, scores: np.ndarray, quarter: bool = False) -> dict:
        """Rank the correct target, breaking exact ties by chronological position."""
        if scores.shape != (len(self.rows), len(self.ids)) or not np.isfinite(scores).all():
            raise ValueError("Invalid gallery scores")
        cols = np.arange(len(self.ids))
        valid = self.quarter[self.truth, None] == self.quarter if quarter else np.ones((1, len(cols)), bool)
        actual = scores[np.arange(len(scores)), self.truth, None]
        better = (scores > actual) | ((scores == actual) & (cols < self.truth[:, None]))
        ranks = 1 + np.sum(better & valid, axis=1)
        n = np.broadcast_to(valid.sum(axis=1), ranks.shape)
        winners = np.argmax(np.where(valid, scores, -np.inf), axis=1)
        order = np.argsort(ranks)
        median = ranks[order[np.searchsorted(np.cumsum(self.weights[order]), 0.5)]]
        return dict(
            ranks=ranks,
            winners=winners,
            sizes=n,
            top1=self.weights @ (ranks == 1),
            top5=self.weights @ (ranks <= 5),
            chance=self.weights @ (1 / n),
            chance5=self.weights @ (np.minimum(n, 5) / n),
            median=int(median),
        )

    def shifts(self, winners: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Shift the correct timeline identically for all viewers, retaining per-query weights."""
        distribution = np.bincount(
            (winners - self.truth) % len(self.ids), weights=self.weights, minlength=len(self.ids)
        )
        return distribution[offsets]


def macro(results: list[dict], key: str) -> float:
    """Give each film equal weight after averaging its queries within viewer and group."""
    return float(np.mean([r[key] for r in results]))


def paired_interval(galleries: list[Gallery], model: list[dict], other: list[dict], seed: int) -> tuple:
    """Bootstrap paired top-1 gains across acquisition groups on fixed films."""
    groups = sorted(set.union(*(set(g.group) for g in galleries)))
    diff = np.full((len(groups), len(galleries)), np.nan)
    for j, (g, a, b) in enumerate(zip(galleries, model, other, strict=True)):
        hits = (a["ranks"] == 1).astype(float) - (b["ranks"] == 1)
        for i, group in enumerate(groups):
            keep = g.group == group
            if keep.any():
                diff[i, j] = np.average(hits[keep], weights=g.weights[keep])
    draws = np.random.default_rng(seed).integers(len(groups), size=(2000, len(groups)))
    bootstrap = np.nanmean(np.nanmean(diff[draws], axis=1), axis=1)
    return (macro(model, "top1") - macro(other, "top1"), *np.nanpercentile(bootstrap, [2.5, 97.5]))
