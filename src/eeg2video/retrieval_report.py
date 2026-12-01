"""Portable figures and a reading guide for a frozen-head validation run."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def learning_curves(report: Path, history: list[dict], best: int, chance: dict) -> None:
    """Plot contrastive loss and retrieval accuracy for both roles."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, title in zip(
        axes, ("loss", "top1", "top5"), ("Soft-target loss", "Within-film top-1", "Within-film top-5"), strict=True
    ):
        for role, color in (("train", "#226b75"), ("val", "#ad5128")):
            scale = 1 if metric == "loss" else 100
            ax.plot(
                [h["step"] for h in history], [scale * h[f"{role}_{metric}"] for h in history], label=role, color=color
            )
        if metric != "loss":
            ax.axhline(
                100 * chance["chance" if metric == "top1" else "chance5"], color="gray", ls=":", label="uniform chance"
            )
        ax.axvline(best, color="black", alpha=0.5, ls="--", label="selected step")
        ax.set(title=title, xlabel="Optimizer step", ylabel="Cross-entropy" if metric == "loss" else "Accuracy (%)")
    axes[-1].legend(fontsize=8)
    fig.savefig(report / "learning_curves.png", dpi=170)
    plt.close(fig)


def make_figures(
    report: Path, history: list[dict], summary: list[dict], byfilm: list[dict], best: int, status: dict
) -> None:
    """Plot matched training and validation measurements plus validation baseline comparisons."""
    learning_curves(report, history, best, summary[0])
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    for ax, gallery in zip(axes, ("full", "quarter"), strict=True):
        for i, (model, color) in enumerate(
            (("aligned", "#226b75"), ("binned_ridge", "#b47738"), ("random_floor", "#70798b"))
        ):
            rows = [r for r in byfilm if r["gallery"] == gallery and r["model"] == model]
            x = np.arange(len(rows))
            ax.bar(x + (i - 1) * 0.23, [100 * r["top1"] for r in rows], 0.22, label=model, color=color)
        ax.scatter(x, [100 * r["chance"] for r in rows], marker="_", s=160, c="black", label="uniform chance")
        ax.set(
            xticks=x,
            xticklabels=[r["film"] for r in rows],
            xlabel="Film",
            ylabel="Top-1 (%)",
            title="Full film gallery" if gallery == "full" else "Candidates in the same quarter of the film",
        )
    axes[0].legend(ncol=4, fontsize=8)
    fig.savefig(report / "validation_by_film.png", dpi=170)
    plt.close(fig)
    text = [
        "# Frozen-head retrieval · validation",
        "",
        f"The selected checkpoint is step {best}. The binned-EEG ridge penalty is {status['ridge_alpha']}.",
        "",
        "| Gallery | Model | Top-1 | Top-5 | Top-1 chance |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary:
        text.append(
            f"| {row['gallery']} | {row['model']} | {row['top1']:.2%} | {row['top5']:.2%} | {row['chance']:.2%} |"
        )
    text.extend(
        [
            "",
            "![Training and validation curves](learning_curves.png)",
            "",
            "Loss uses 16 fixed, film-balanced batches per role with dropout disabled. "
            "Accuracy uses every eligible query in the role and all familiar moments of its film. "
            "The vertical line marks the checkpoint chosen by validation top-1.",
            "",
            "![Within-film results](validation_by_film.png)",
            "",
            f"The 95th percentile of the checkpoint-selection-adjusted circular null was "
            f"{status['checkpoint_adjusted_shift_p95']:.2%} "
            f"(one-sided p = {status['checkpoint_adjusted_shift_p']:.4f}). "
            "Each shift moves the correct labels together across viewers within a film. "
            "The quarter gallery compares candidates from the same quarter of that film; its chance level increases.",
            "",
            "Queries are averaged within viewer, then acquisition group, then film. "
            "See paired_differences.csv for group-bootstrap intervals on the fixed films, per_film.csv for "
            "hits and median ranks, and query_ranks.csv for individual predictions. "
            "All comparisons use validation groups. Checkpoint and ridge selection use those same groups.",
        ]
    )
    (report / "findings.md").write_text("\n".join(text) + "\n")
