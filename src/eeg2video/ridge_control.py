"""Compare linear retrieval readouts with completed frozen-head runs on the same queries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .audit import write_rows
from .cache import env_path, new_directory, read_rows
from .probe import ALPHAS
from .retrieval import Data, evaluate, ridge_scores
from .retrieval_metrics import macro, paired_interval


def aligned_results(data: Data, report: Path) -> dict:
    """Match saved contrastive ranks to validation rows and verify cache identity and gallery sizes."""
    config = json.loads((report / "config.json").read_text())
    if (
        config["inputs"] != data.meta["inputs"]
        or config["vision_hashes"] != data.vision_hashes
        or config["feature_hashes"] != data.feature_hashes
    ):
        raise ValueError(f"Incompatible inputs for {report}")
    indexed = {}
    for r in read_rows(report / "query_ranks.csv"):
        if r["model"] == "aligned":
            key = (r["gallery"], r["film"], r["participant"], r["group"], r["moment_id"])
            if key in indexed:
                raise ValueError(f"Duplicate query {key}")
            indexed[key] = r
    results = {}
    for kind in ("full", "quarter"):
        results[kind] = []
        for g in data.galleries["val"]:
            ranks = []
            for j, row in enumerate(g.rows):
                key = kind, g.film, row["participant"], row["group"], row["moment_id"]
                r = indexed.pop(key)
                n = len(g.ids) if kind == "full" else int(np.sum(g.quarter == g.quarter[g.truth[j]]))
                rank = int(r["rank"])
                if int(r["candidates"]) != n or not 1 <= rank <= n:
                    raise ValueError(f"Inconsistent gallery for {key}")
                ranks.append(rank)
            ranks = np.asarray(ranks)
            results[kind].append(dict(ranks=ranks, top1=g.weights @ (ranks == 1), top5=g.weights @ (ranks <= 5)))
    if indexed:
        raise ValueError(f"Unexpected queries in {report}")
    return results


def compare(root: Path, split: str, runs: list[str], out: Path) -> None:
    """Fit each ridge control once, then score both galleries and bootstrap paired validation gains."""
    data = Data(root, split, "cpu")
    galleries = data.galleries["val"]
    models = {name: aligned_results(data, root / "stage3" / split / name / "report") for name in runs}
    grid = []
    summary = []
    films = []
    differences = []
    selected = {}
    with new_directory(out) as work:
        for name in ("binned", "pretrained"):
            scores, alpha, trials = ridge_scores(data, name, (*ALPHAS, 100_000, 1_000_000))
            label = name + "_ridge"
            selected[label] = alpha
            grid.extend(dict(model=label, **r) for r in trials)
            models[label] = {kind: evaluate(galleries, scores, kind == "quarter") for kind in ("full", "quarter")}
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, kind in zip(axes, ("full", "quarter"), strict=True):
            for name, res in models.items():
                scores = res[kind]
                summary.append(dict(model=name, gallery=kind, top1=macro(scores, "top1"), top5=macro(scores, "top5")))
                films.extend(
                    dict(model=name, gallery=kind, film=g.film, top1=r["top1"], top5=r["top5"])
                    for g, r in zip(galleries, scores, strict=True)
                )
                for baseline in selected:
                    if name == baseline or name == "binned_ridge":
                        continue
                    delta, low, high = paired_interval(galleries, scores, models[baseline][kind], 42)
                    differences.append(
                        dict(model=name, baseline=baseline, gallery=kind, delta_top1=delta, low=low, high=high)
                    )
                ax.plot([g.film for g in galleries], [100 * r["top1"] for r in scores], marker="o", label=name)
            ax.set(
                title="Full film" if kind == "full" else "Same quarter", xlabel="Film", ylabel="Validation top-1 (%)"
            )
        axes[-1].legend(fontsize=7)
        fig.savefig(work / "by_film.png", dpi=160)
        plt.close(fig)
        for name, rows in (
            ("summary", summary),
            ("per_film", films),
            ("paired_differences", differences),
            ("ridge_grid", grid),
        ):
            write_rows(work / f"{name}.csv", rows)
        (work / "result.json").write_text(
            json.dumps(
                dict(
                    split=split,
                    aligned_runs=runs,
                    selected_alpha=selected,
                    inputs=data.meta["inputs"],
                    feature_hashes=data.feature_hashes,
                    vision_hashes=data.vision_hashes,
                ),
                indent=2,
            )
        )
    print(f"Copy the comparison report from {out}")


def main() -> None:
    """Run the CPU controls against one or more previously scored contrastive checkpoints."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="seed-42")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = env_path("STAGE1_DIR", "data/stage1")
    compare(root, args.split, args.runs, args.output or root / "stage3" / args.split / "ridge-controls")


if __name__ == "__main__":
    main()
