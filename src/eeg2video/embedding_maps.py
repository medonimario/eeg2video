"""Compare paired validation embeddings before and after EEG–video contrastive training."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.nn.functional import normalize
from umap import UMAP

from .audit import write_rows
from .cache import env_path, model_cache_dir, new_directory
from .finetune import encode_batch, load_windows
from .probe import MODEL, REV
from .retrieval import Data, Heads


def sample_rows(data: Data, seed: int) -> np.ndarray:
    """Choose one held-out EEG observation per movie moment in gallery order."""
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(np.flatnonzero((data.truth == i) & ~data.train)) for i in range(len(data.keys))])


def project(method: str, values: np.ndarray, seed: int) -> np.ndarray:
    """Compute a seeded two-dimensional map from the supplied native or shared space."""
    if method == "PCA":
        return PCA(2, svd_solver="full").fit_transform(values)
    if method == "t-SNE":
        return TSNE(perplexity=min(30, len(values) - 1), init="pca", random_state=seed).fit_transform(values)
    return UMAP(n_neighbors=min(15, len(values) - 1), min_dist=0.1, random_state=seed, n_jobs=1).fit_transform(values)


def pair_metrics(eeg: np.ndarray, video: np.ndarray, shared: bool) -> dict:
    """Compare within-film geometry, and score matched pairs when the heads share coordinates."""
    x, v = (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12) for a in (eeg, video))
    upper = np.triu_indices(len(x), 1)
    metrics = {"geometry_spearman": float(spearmanr((x @ x.T)[upper], (v @ v.T)[upper]).statistic)}
    if shared:
        scores = x @ v.T
        matched = scores.diagonal().mean()
        other = scores[~np.eye(len(x), dtype=bool)].mean()
        metrics.update(matched_cosine=matched, other_cosine=other, cosine_gain=matched - other)
    return metrics


def checkpoint(run: Path, data: Data, tuned: bool) -> tuple[dict, dict]:
    """Load the report-selected state after verifying split and feature provenance."""
    report = run / "report"
    config = json.loads((report / "config.json").read_text())
    step = json.loads((report / "result.json").read_text())["selected_step"]
    hashes = config["features" if tuned else "feature_hashes"]
    if (config["inputs"], config["vision_hashes"], hashes) != (
        data.meta["inputs"],
        data.vision_hashes,
        data.feature_hashes,
    ):
        raise ValueError(f"Checkpoint inputs differ from the loaded caches: {run}")
    state = torch.load(run / f"{'best' if tuned else 'step'}-{step}.pt", map_location="cpu", weights_only=True)
    if state["step"] != step or not np.array_equal(state["visual_mean"].numpy(), data.center):
        raise ValueError(f"Checkpoint step or visual centering differs: {run}")
    return config, state


def map_report(output: Path, pairs: dict, native: dict, records: list[dict], seed: int) -> None:
    """Save native maps and shared maps fitted jointly across stages, plus keyed coordinates and metrics."""
    films = np.array([int(r["film"]) for r in records])
    stages = list(pairs)
    metrics = []
    for label, (x, v) in {**native, **pairs}.items():
        for film in np.unique(films):
            use = films == film
            metrics.append(dict(stage=label, film=film, **pair_metrics(x[use], v[use], label in pairs)))
    for row in metrics:
        for key in ("matched_cosine", "other_cosine", "cosine_gain"):
            row.setdefault(key, "")
    write_rows(output / "alignment.csv", metrics)
    joined = np.concatenate([a for pair in pairs.values() for a in pair])
    coordinates = []
    colors = {film: plt.get_cmap("tab10")(i) for i, film in enumerate(np.unique(films))}
    for method in ("PCA", "t-SNE", "UMAP"):
        shared = project(method, joined, seed).reshape(len(stages), 2, len(records), 2)
        if method == "PCA":
            fig, axes = plt.subplots(
                1,
                len(stages) - 1,
                squeeze=False,
                sharex=True,
                sharey=True,
                figsize=(6 * (len(stages) - 1), 5),
                layout="constrained",
            )
            for ax, name, target in zip(axes.flat, stages[1:], shared[1:], strict=True):
                for film, color in colors.items():
                    members = np.flatnonzero(films == film)
                    moment = members[len(members) // 2]
                    for mod, marker in enumerate(("o", "^")):
                        start, end = shared[0, mod, moment], target[mod, moment]
                        ax.scatter(*start, marker=marker, s=45, facecolors="none", edgecolors=color)
                        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=color, alpha=0.7))
                        ax.scatter(*end, marker=marker, s=42, color=color)
                ax.set(title=name, xlabel="Shared PC 1", ylabel="Shared PC 2", aspect="equal")
            fig.suptitle("From initialization to selected weights · one moment per film")
            fig.legend(
                handles=[
                    plt.Line2D([], [], marker=marker, color="gray", ls="", label=label)
                    for marker, label in (("o", "EEG"), ("^", "Video"))
                ],
                loc="outside lower center",
                ncols=2,
            )
            fig.savefig(output / "pca_movement.png", dpi=160)
            plt.close(fig)
        for kind in ("native", "shared"):
            if kind == "native":
                panels = [
                    ("Frozen REVE", [("EEG", project(method, native["Raw encoders"][0], seed))]),
                    ("Frozen V-JEPA-2", [("Video", project(method, native["Raw encoders"][1], seed))]),
                ]
                if "Tuned encoder" in native:
                    panels.append(("Tuned REVE", [("EEG", project(method, native["Tuned encoder"][0], seed))]))
            else:
                panels = [(s, list(zip(("EEG", "Video"), z, strict=True))) for s, z in zip(stages, shared, strict=True)]
            fig, axes = plt.subplots(
                1,
                len(panels),
                figsize=(5 * len(panels), 5),
                squeeze=False,
                sharex=kind == "shared",
                sharey=kind == "shared",
                layout="constrained",
            )
            for ax, (name, groups) in zip(axes.flat, panels, strict=True):
                for modality, xy in groups:
                    for film, color in colors.items():
                        use = films == film
                        ax.scatter(*xy[use].T, s=12, alpha=0.55, color=color, marker="o" if modality == "EEG" else "^")
                    for row, (u, v) in zip(records, xy, strict=True):
                        coordinates.append(
                            dict(method=method, space=kind, panel=name, modality=modality, **row, x=u, y=v)
                        )
                if kind == "shared":
                    for film in colors:
                        i = np.flatnonzero(films == film)[len(np.flatnonzero(films == film)) // 2]
                        ax.plot(*np.stack([xy[i] for _, xy in groups]).T, color=colors[film], lw=1.4)
                ax.set(title=name, xticks=[], yticks=[], aspect="equal")
            fig.suptitle(
                f"{method} · "
                + (
                    "Independent encoder maps"
                    if kind == "native"
                    else "Shared map · circles EEG, triangles video · one matched link per film"
                )
            )
            handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=f"Film {f}") for f, c in colors.items()]
            fig.legend(handles=handles, loc="outside lower center", ncols=len(colors))
            fig.savefig(output / f"{method.lower()}_{kind}.png", dpi=160)
            plt.close(fig)
    write_rows(output / "coordinates.csv", coordinates)


@torch.inference_mode()
def run_maps(root: Path, args: argparse.Namespace) -> Path:
    """Reconstruct matched initialization and selected checkpoints on a fixed validation sample."""
    data = Data(root, args.split, "cpu")
    idx = sample_rows(data, args.sample_seed)
    records = [
        {k: data.rows[i][k] for k in ("recording_id", "participant", "group", "moment_id", "film", "anchor")}
        for i in idx
    ]
    tier = root / "finetune" / "tier-a" / args.split / args.tier_a if args.tier_a else None
    reference = json.loads((tier / "report/config.json").read_text())["reference"] if tier else args.frozen
    frozen = root / "stage3" / args.split / reference
    destination = args.output or (tier or frozen) / f"embedding-maps-sample-{args.sample_seed}"
    with new_directory(destination) as out:
        config, state = checkpoint(frozen, data, False)
        torch.manual_seed(config["seed"])
        heads = Heads().eval()
        x, v = data.eeg[idx], data.video
        native = {"Raw encoders": (x.numpy(), (v.numpy() + data.center))}
        pairs = {}

        def add_pair(name: str, features: torch.Tensor) -> None:
            """Store the same L2-normalized head outputs used for retrieval."""
            pairs[name] = (heads.encode(features).numpy(), normalize(heads.vision(v), dim=-1).numpy())

        add_pair("Initialized heads", x)
        heads.load_state_dict(state["heads"])
        add_pair("Trained heads", x)
        meta = dict(
            split=args.split,
            sample_seed=args.sample_seed,
            training_seed=config["seed"],
            reference=reference,
            frozen_step=state["step"],
            moments=len(idx),
            inputs=config["inputs"],
        )
        if tier:
            from transformers import AutoModel

            config_t, state = checkpoint(tier, data, True)
            if config_t["seed"] != config["seed"]:
                raise ValueError("Use a frozen reference with the same head initialization seed")
            encoder = (
                AutoModel.from_pretrained(
                    MODEL, revision=REV, code_revision=REV, trust_remote_code=True, cache_dir=model_cache_dir()
                )
                .to(args.device)
                .eval()
            )
            encoder.load_state_dict(state["encoder"])
            windows = load_windows(root, args.split, data, indices=idx)
            positions = torch.from_numpy(np.load(root / "base/positions.npy")).to(args.device)
            tuned = encode_batch(encoder, windows, np.arange(len(idx)), positions, args.microbatch).cpu()
            heads.load_state_dict(state["heads"])
            native["Tuned encoder"] = (tuned.numpy(), native["Raw encoders"][1])
            add_pair("Fine-tuned REVE + heads", tuned)
            meta.update(tier_a=tier.name, tier_a_step=state["step"])
        map_report(out, pairs, native, records, args.sample_seed)
        (out / "config.json").write_text(json.dumps(meta, indent=2))
    return destination


def main() -> None:
    """Generate embedding figures for a completed frozen or Tier A run."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tier-a")
    source.add_argument("--frozen")
    parser.add_argument("--split", default="seed-42")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.microbatch < 1:
        parser.error("--microbatch must be positive")
    print(run_maps(env_path("STAGE1_DIR", "data/stage1"), args))


if __name__ == "__main__":
    main()
