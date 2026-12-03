"""Matched frozen-head experiment with viewer calibration from other familiar films."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .audit import write_rows
from .cache import env_path, file_hash
from .retrieval import Data, Heads, evaluate, head_scores, shifted_macro, train
from .retrieval_metrics import Gallery, macro, paired_interval
from .retrieval_report import learning_curves
from .ridge_control import aligned_results
from .tracking import log_result, track


def center_viewers(features: np.ndarray, rows: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Subtract each viewer's window-weighted mean from their other eligible films in the same role."""
    films = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        films[row["role"], row["participant"]][row["film"]].append(i)
    centered = np.empty_like(features)
    audit = []
    for (role, person), recordings in films.items():
        if len(recordings) < 2:
            raise ValueError(f"No other-film calibration EEG for {person} in {role}")
        for film, indices in recordings.items():
            others = sorted(recordings.keys() - {film}, key=int)
            source = np.concatenate([recordings[f] for f in others])
            centered[indices] = features[indices] - features[source].mean(axis=0, dtype=np.float64)
            audit.append(
                dict(
                    role=role,
                    participant=person,
                    target_film=film,
                    target_windows=len(indices),
                    calibration_films=" ".join(others),
                    calibration_windows=len(source),
                )
            )
    return centered, audit


def cosine_gap(gallery: Gallery, scores: np.ndarray) -> float:
    """Average true-minus-other cosine with the same nested weights used for retrieval."""
    matched = scores[np.arange(len(scores)), gallery.truth]
    wrong = (scores.sum(1, dtype=np.float64) - matched) / (scores.shape[1] - 1)
    return float(gallery.weights @ (matched - wrong))


def compare(
    report: Path, galleries: list[Gallery], scores: list, original_scores: list, saved: dict, seed: int
) -> tuple[list, list]:
    """Compare checkpoints on identical queries, including film sensitivities and paired group intervals."""
    summary, films, intervals, queries = [], [], [], []
    for kind in ("full", "quarter"):
        new = evaluate(galleries, scores, kind == "quarter")
        reference = saved[kind]
        delta, low, high = paired_interval(galleries, new, reference, seed)
        intervals.append(dict(gallery=kind, delta_top1=delta, low=low, high=high))
        for label, results in (("uncentered", reference), ("centered", new)):
            summary.append(
                dict(
                    model=label,
                    gallery=kind,
                    top1=macro(results, "top1"),
                    top5=macro(results, "top5"),
                    chance=macro(new, "chance"),
                    chance5=macro(new, "chance5"),
                )
            )
        for g, a, b, raw, calibrated in zip(galleries, reference, new, original_scores, scores, strict=True):
            entry = dict(
                gallery=kind,
                film=g.film,
                uncentered_top1=a["top1"],
                centered_top1=b["top1"],
                uncentered_top5=a["top5"],
                centered_top5=b["top5"],
                delta_top1=b["top1"] - a["top1"],
                delta_top5=b["top5"] - a["top5"],
                uncentered_full_cosine_gap=cosine_gap(g, raw),
                centered_full_cosine_gap=cosine_gap(g, calibrated),
            )
            films.append(entry)
            for row, old, current in zip(g.rows, a["ranks"], b["ranks"], strict=True):
                queries.append(
                    dict(
                        gallery=kind,
                        participant=row["participant"],
                        group=row["group"],
                        film=g.film,
                        moment_id=row["moment_id"],
                        uncentered_rank=old,
                        centered_rank=current,
                    )
                )
        for entry in films:
            if entry["gallery"] == kind:
                entry["delta_top1_without_this_film"] = np.mean(
                    [r["delta_top1"] for r in films if r["gallery"] == kind and r["film"] != entry["film"]]
                )
    for name, rows in (
        ("summary", summary),
        ("per_film", films),
        ("paired_differences", intervals),
        ("query_ranks", queries),
    ):
        write_rows(report / f"{name}.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    full = [r for r in films if r["gallery"] == "full"]
    for ax, key, title in zip(axes, ("delta_top1", "delta_top5"), ("Top-1", "Top-5"), strict=True):
        ax.bar([r["film"] for r in full], [100 * r[key] for r in full], color="#277e79")
        ax.axhline(0, color="black", lw=0.8)
        ax.set(title=f"Whole-film {title} change", xlabel="Film", ylabel="Centered minus uncentered (pp)")
    fig.savefig(report / "centering_by_film.png", dpi=160)
    plt.close(fig)
    return summary, intervals


@torch.no_grad()
def viewer_neighbors(data: Data, heads: Heads, features: torch.Tensor, indices: np.ndarray) -> float:
    """Measure same-viewer frequency among five closest projected EEG windows from different films."""
    vectors = heads.eval().encode(features[indices])
    films = np.array([data.rows[i]["film"] for i in indices])
    viewers = np.array([data.rows[i]["participant"] for i in indices])
    scores = (vectors @ vectors.T).cpu().numpy()
    scores[films[:, None] == films[None, :]] = -np.inf
    k = min(5, min(np.sum(films != f) for f in films))
    nearest = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean(viewers[nearest] == viewers[:, None]))


def run(root: Path, split: str, reference: str, name: str, device: str) -> Path:
    """Inherit the baseline training settings and compare independently selected checkpoints."""
    baseline = root / "stage3" / split / reference
    config = json.loads((baseline / "report/config.json").read_text())
    data = Data(root, split, device)
    saved = aligned_results(data, baseline / "report")
    selected = json.loads((baseline / "report/result.json").read_text())["selected_step"]
    ckpt = baseline / f"step-{selected}.pt"
    state = torch.load(ckpt, map_location=device, weights_only=True)
    if state["step"] != selected or not np.array_equal(state["visual_mean"].cpu().numpy(), data.center):
        raise ValueError("Reference checkpoint differs from selected step or gallery mean")
    heads = Heads().to(device)
    heads.load_state_dict(state["heads"])
    g = data.galleries["val"]
    raw = head_scores(heads, data.eeg, data.video, g)
    rng = np.random.default_rng(42)
    idx = np.array(
        [rng.choice(np.flatnonzero((data.truth == i) & ~data.train)) for i in np.unique(data.truth[~data.train])]
    )
    before = viewer_neighbors(data, heads, data.eeg, idx)
    centered, audit = center_viewers(data.features["pretrained"], data.rows)
    data.eeg = torch.as_tensor(centered, device=device)
    folder = root / "centering" / split / name
    folder.mkdir(parents=True, exist_ok=False)
    report = folder / "report"
    report.mkdir()
    write_rows(report / "calibration.csv", audit)
    settings = dict(
        config,
        run=name,
        reference=reference,
        reference_step=selected,
        reference_checkpoint_sha256=file_hash(ckpt),
        calibration="same viewer and role, all eligible windows of other familiar films",
        device=device,
    )
    (report / "config.json").write_text(json.dumps(settings, indent=2))
    args = argparse.Namespace(**settings)
    rng = np.random.default_rng(args.seed)
    offsets = [rng.integers(max(1, math.ceil(len(f.ids) / 4)), 1 + math.floor(len(f.ids) * 0.75), size=2000) for f in g]
    torch.manual_seed(args.seed)
    with track(folder, "viewer-centering", settings) as tracker:
        model, best, history, null_max, _ = train(data, args, folder, offsets, tracker)
        scores = head_scores(model, data.eeg, data.video, g)
        summary, intervals = compare(report, g, scores, raw, saved, args.seed)
        results = evaluate(g, scores)
        null = shifted_macro(g, results, offsets)
        observed = macro(results, "top1")
        status = dict(
            selected_step=best,
            delta_top1=intervals[0]["delta_top1"],
            viewer_neighbor_sample_seed=42,
            viewer_neighbor_moments=len(idx),
            uncentered_same_viewer_neighbors=before,
            centered_same_viewer_neighbors=viewer_neighbors(data, model, data.eeg, idx),
            selected_checkpoint_shift_p95=float(np.quantile(null, 0.95)),
            checkpoint_adjusted_shift_p=float((1 + sum(null_max >= observed)) / (len(null_max) + 1)),
        )
        (report / "result.json").write_text(json.dumps(status, indent=2))
        learning_curves(report, history, best, summary[0])
        log_result(tracker, report)
    return report


def main() -> None:
    """Launch one new leave-one-film-out centering ablation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="frozen-heads-trainseed43-30514453")
    parser.add_argument("--split", default="seed-42")
    parser.add_argument("--run", default="viewer-centered-seed43")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(run(env_path("STAGE1_DIR", "data/stage1"), args.split, args.reference, args.run, args.device))


if __name__ == "__main__":
    main()
