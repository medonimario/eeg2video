"""Tier A: fine-tune pretrained REVE on the familiar-film, new-viewer retrieval task."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel

from .audit import write_rows
from .cache import env_path, file_hash, model_cache_dir, read_rows
from .partition import normalize_window
from .probe import MODEL, REV
from .retrieval import Data, Heads, Sampler, evaluate, head_scores, lr_at, objective, ridge_scores, shifted_macro
from .retrieval_metrics import Gallery, macro, paired_interval
from .retrieval_report import learning_curves
from .ridge_control import aligned_results
from .tracking import log_result, log_step, track


def load_windows(root: Path, split: str, data: Data, indices: np.ndarray | None = None) -> torch.Tensor:
    """Materialize normalized EEG windows in the requested feature-row order."""
    base = root / "base"
    records = {r["recording_id"]: r for r in read_rows(base / "recordings.csv")}
    indices = np.arange(len(data.rows)) if indices is None else indices
    values = np.empty((len(indices), 64, 400), np.float32)
    previous = None
    with np.load(root / "splits" / split / "train_stats.npz") as stats:
        mean, std = stats["mean_uv"], stats["std_uv"]
    for i, index in enumerate(indices):
        r = data.rows[index]
        key = r["recording_id"]
        if key != previous:
            path = base / records[key]["eeg_path"]
            digest = records[key].get("cache_sha256")
            if digest and file_hash(path) != digest:
                raise ValueError(f"Changed EEG cache for {key}")
            signal = np.load(path, mmap_mode="r")
            previous = key
        start = int(r["anchor"]) * 400
        values[i] = normalize_window(signal[:, start : start + 400], mean, std)[0]
    return torch.from_numpy(values)


def encode_batch(
    encoder: torch.nn.Module, windows: torch.Tensor, indices: np.ndarray, positions: torch.Tensor, microbatch: int
) -> torch.Tensor:
    """Keep one contrastive batch while rematerializing encoder activations per microbatch."""
    chunks = []
    for first in range(0, len(indices), microbatch):
        x = windows[indices[first : first + microbatch]].to(positions.device)
        pos = positions.expand(len(x), -1, -1)
        if torch.is_grad_enabled():
            tokens = checkpoint(encoder, x, pos, use_reentrant=False)
        else:
            tokens = encoder(x, pos)
        chunks.append(tokens.mean(dim=(1, 2)))
    return torch.cat(chunks)


def monitor_groups(data: Data, seed: int) -> list[Gallery]:
    """Sample up to four fixed windows per training recording for inexpensive training curves."""
    rng = np.random.default_rng(seed)
    anchors = np.empty(len(data.keys), dtype=int)
    for g in data.galleries["train"]:
        anchors[g.ids] = np.arange(len(g.ids))
    selected = []
    for g in data.galleries["train"]:
        indices = []
        for person in sorted({r["participant"] for r in g.rows}):
            pool = [i for i in g.indices if data.rows[i]["participant"] == person]
            indices.extend(rng.choice(pool, min(4, len(pool)), replace=False))
        selected.append(Gallery(data.rows, np.sort(indices), g.ids, data.truth, anchors))
    return selected


def save_state(path: Path, state: dict) -> None:
    """Atomically publish a complete checkpoint on the destination volume."""
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def fit(root: Path, args: argparse.Namespace) -> Path:
    """Run or resume matched encoder fine-tuning, then score the selected checkpoint."""
    if min(args.microbatch, args.batch_size, args.steps, args.backbone_lr) <= 0:
        raise ValueError("Batch sizes, update count and backbone learning rate must be positive")
    data = Data(root, args.split, args.device)
    reference = root / "stage3" / args.split / args.reference / "report"
    frozen = aligned_results(data, reference)
    run = root / "finetune" / "tier-a" / args.split / args.run
    report = run / "report"
    run.mkdir(parents=True, exist_ok=args.resume)
    report.mkdir(exist_ok=args.resume)
    params = {k: v for k, v in vars(args).items() if k != "resume"}
    config = dict(
        **params,
        inputs=data.meta["inputs"],
        vision_hashes=data.vision_hashes,
        features=data.feature_hashes,
        encoder_revision=REV,
        head_lr=1e-4,
        head_final_lr=1e-6,
        backbone_final_lr=args.backbone_lr / 100,
        teacher_temperature=0.05,
        exact_match_weight=0.5,
        optimizer="Adam",
        weight_decay=0,
        gradient_norm_cap=1,
        warmup_steps=55,
        checkpoint_every=55,
        training_curve_windows_per_recording=4,
        validation_queries=int((~data.train).sum()),
        training_queries=int(data.train.sum()),
        ridge_alpha=100000,
        evaluation_every=275,
        reference_ranks=file_hash(reference / "query_ranks.csv"),
    )
    cfg = report / "config.json"
    if args.resume:
        if json.loads(cfg.read_text()) != config:
            raise ValueError("Resume configuration or input fingerprints changed")
        if (report / "result.json").exists():
            return report
    else:
        cfg.write_text(json.dumps(config, indent=2))
    with track(run, "tier-a", config, args.resume) as tracker:
        train_run(root, args, data, frozen, run, tracker)
        log_result(tracker, report)
    return report


def train_run(root: Path, args: argparse.Namespace, data: Data, frozen: dict, run: Path, tracker) -> None:
    """Train and measure throughput on the execution host."""
    report = run / "report"
    windows = load_windows(root, args.split, data)
    positions = torch.from_numpy(np.load(root / "base" / "positions.npy")).to(args.device)
    encoder = AutoModel.from_pretrained(
        MODEL, revision=REV, code_revision=REV, trust_remote_code=True, cache_dir=model_cache_dir()
    ).to(args.device)
    torch.manual_seed(args.seed)
    heads = Heads().to(args.device)
    opt = torch.optim.Adam([{"params": heads.parameters()}, {"params": encoder.parameters()}], weight_decay=0)
    samplers = {role: Sampler(g, args.batch_size, args.seed + i) for i, (role, g) in enumerate(data.galleries.items())}
    fixed = {role: [sampler.draw() for _ in range(16)] for role, sampler in samplers.items()}
    monitored = {"train": monitor_groups(data, args.seed), "val": data.galleries["val"]}
    ids = np.unique(
        np.concatenate([g.indices for groups in monitored.values() for g in groups] + fixed["train"] + fixed["val"])
    )
    rng = np.random.default_rng(args.seed)
    offsets = [
        rng.integers(max(1, int(np.ceil(len(g.ids) / 4))), 1 + int(0.75 * len(g.ids)), size=2000)
        for g in monitored["val"]
    ]
    history = []
    best = -1.0
    best_step = 0
    start = 0
    null_max = None
    last = run / "latest.pt"
    if args.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        encoder.load_state_dict(state["encoder"])
        heads.load_state_dict(state["heads"])
        opt.load_state_dict(state["optimizer"])
        samplers["train"].rng.bit_generator.state = state["sampler"]
        torch.set_rng_state(state["cpu_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["device_rng"])
        best, best_step, start, history, null_max = (
            state["best"],
            state["best_step"],
            state["step"] + 1,
            state["history"],
            state["null_max"],
        )
        del state
    timing_path = report / "timing.json"
    timing = json.loads(timing_path.read_text()) if args.resume and timing_path.exists() else {}
    block_start = perf_counter()
    first_update = max(1, start)
    for step in range(start, args.steps + 1):
        metrics = {}
        if step:
            encoder.train()
            heads.train()
            idx = samplers["train"].draw()
            rate = lr_at(step, args.steps)
            opt.param_groups[0]["lr"] = rate
            opt.param_groups[1]["lr"] = rate * (args.backbone_lr / 1e-4)
            opt.zero_grad(set_to_none=True)
            pooled = encode_batch(encoder, windows, idx, positions, args.microbatch)
            loss = objective(*heads(pooled, data.video[data.targets[idx]]))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                [*heads.parameters(), *encoder.parameters()], 1.0, error_if_nonfinite=True
            )
            opt.step()
        evaluate_now = step % 275 == 0 or step == args.steps
        if step and (step % 10 == 0 or step % 55 == 0 or evaluate_now):
            metrics.update(
                update_loss=loss.item(),
                gradient_norm=grad.item(),
                head_lr=opt.param_groups[0]["lr"],
                backbone_lr=opt.param_groups[1]["lr"],
            )
        if evaluate_now:
            evaluation_start = perf_counter()
            encoder.eval()
            heads.eval()
            entry = dict(
                step=step,
                head_lr=opt.param_groups[0]["lr"] if step else 0,
                backbone_lr=opt.param_groups[1]["lr"] if step else 0,
                grad_norm=grad.item() if step else None,
            )
            with torch.no_grad():
                features = torch.empty_like(data.eeg)
                for batch in np.array_split(ids, max(1, int(np.ceil(len(ids) / args.microbatch)))):
                    features[batch] = encode_batch(encoder, windows, batch, positions, args.microbatch)
                if step == 0:
                    idx = fixed["train"][0]
                    entry["initial_cache_max_error"] = (features[idx] - data.eeg[idx]).abs().max().item()
                for role, g in monitored.items():
                    entry[f"{role}_loss"] = float(
                        np.mean(
                            [objective(*heads(features[b], data.video[data.targets[b]])).item() for b in fixed[role]]
                        )
                    )
                    results = evaluate(g, head_scores(heads, features, data.video, g))
                    for metric in ("top1", "top5"):
                        entry[f"{role}_{metric}"] = macro(results, metric)
            if not np.isfinite(entry["val_loss"] + entry["train_loss"]):
                raise ValueError(f"Nonfinite monitoring loss at step {step}")
            timing["eval_seconds"] = perf_counter() - evaluation_start
            metrics.update(entry)
            history.append(entry)
            if step:
                shifted = shifted_macro(monitored["val"], results, offsets)
                null_max = shifted if null_max is None else np.maximum(null_max, shifted)
                if entry["val_top1"] > best:
                    best, best_step = entry["val_top1"], step
                    save_state(
                        run / f"best-{step}.pt",
                        dict(
                            step=step,
                            encoder=encoder.state_dict(),
                            heads=heads.state_dict(),
                            visual_mean=torch.from_numpy(data.center),
                        ),
                    )
            write_rows(report / "history.csv", history)
            print(f"Step {step}: validation top-1 {entry['val_top1']:.2%}", flush=True)
        if step and (step % 55 == 0 or evaluate_now):
            save_state(
                last,
                dict(
                    step=step,
                    best=best,
                    best_step=best_step,
                    encoder=encoder.state_dict(),
                    heads=heads.state_dict(),
                    optimizer=opt.state_dict(),
                    history=history,
                    null_max=null_max,
                    sampler=samplers["train"].rng.bit_generator.state,
                    cpu_rng=torch.get_rng_state(),
                    device_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
                ),
            )
        if step == 0:
            timing_path.write_text(json.dumps(timing, indent=2))
            block_start = perf_counter()
        elif step % 55 == 0 or evaluate_now:
            elapsed = perf_counter() - block_start
            if evaluate_now:
                elapsed -= timing["eval_seconds"]
            seconds_per_step = elapsed / (step - first_update + 1)
            remaining_evals = max(0, (args.steps + 274) // 275 - step // 275) if step < args.steps else 0
            timing.update(step=step, seconds_per_step=seconds_per_step)
            if "eval_seconds" in timing:
                timing["remaining_training_hours"] = (
                    (args.steps - step) * seconds_per_step + remaining_evals * timing["eval_seconds"]
                ) / 3600
                print(
                    f"Step {step}: {seconds_per_step:.2f} s/update including checkpoint I/O; "
                    f"estimated {timing['remaining_training_hours']:.2f} training hours remaining",
                    flush=True,
                )
            metrics.update({f"timing/{k}": v for k, v in timing.items() if k != "step"})
            timing_path.write_text(json.dumps(timing, indent=2))
            block_start = perf_counter()
            first_update = step + 1
        if metrics:
            log_step(tracker, step, metrics)
    write_rows(report / "history.csv", history)
    state = torch.load(run / f"best-{best_step}.pt", map_location="cpu", weights_only=True)
    heads.load_state_dict(state["heads"])
    encoder.load_state_dict(state["encoder"])
    del state
    encoder.eval()
    with torch.no_grad():
        features = torch.empty_like(data.eeg)
        val = np.flatnonzero(~data.train)
        for start in range(0, len(val), args.microbatch):
            batch = val[start : start + args.microbatch]
            features[batch] = encode_batch(encoder, windows, batch, positions, args.microbatch)
        scores = head_scores(heads, features, data.video, monitored["val"])
    results_report(data, scores, frozen, history, best_step, offsets, null_max, report, args.seed)


def results_report(
    data: Data,
    scores: list[np.ndarray],
    frozen: dict,
    history: list[dict],
    best_step: int,
    offsets: list[np.ndarray],
    null_max: np.ndarray,
    report: Path,
    seed: int,
) -> None:
    """Compare single-viewer retrieval with frozen heads and the tuned sensor ridge."""
    galleries = data.galleries["val"]
    ridge, _, _ = ridge_scores(data, "binned", (100000,))
    summary = []
    films = []
    deltas = []
    queries = []
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), layout="constrained")
    null_status = {}
    for kind, ax in zip(("full", "quarter"), axes, strict=True):
        tuned = evaluate(galleries, scores, kind == "quarter")
        controls = {"frozen_heads": frozen[kind], "binned_ridge": evaluate(galleries, ridge, kind == "quarter")}
        for name, res in {"fine_tuned": tuned, **controls}.items():
            summary.append(
                dict(
                    model=name,
                    gallery=kind,
                    top1=macro(res, "top1"),
                    top5=macro(res, "top5"),
                    chance=macro(tuned, "chance"),
                    chance5=macro(tuned, "chance5"),
                )
            )
            for g, r in zip(galleries, res, strict=True):
                films.append(
                    dict(model=name, gallery=kind, film=g.film, queries=len(g.rows), top1=r["top1"], top5=r["top5"])
                )
            ax.plot([g.film for g in galleries], [r["top1"] * 100 for r in res], marker="o", label=name)
        ax.plot([g.film for g in galleries], [r["chance"] * 100 for r in tuned], ls=":", color="gray", label="chance")
        ax.set(title=kind, ylabel="Validation top-1 (%)", xlabel="Film")
        for name, res in controls.items():
            delta, low, high = paired_interval(galleries, tuned, res, seed)
            deltas.append(dict(gallery=kind, baseline=name, delta_top1=delta, low=low, high=high))
        for g, r in zip(galleries, tuned, strict=True):
            for i, row in enumerate(g.rows):
                queries.append(
                    dict(
                        gallery=kind,
                        participant=row["participant"],
                        group=row["group"],
                        film=g.film,
                        moment_id=row["moment_id"],
                        predicted=data.keys[g.ids[r["winners"][i]]],
                        rank=int(r["ranks"][i]),
                        candidates=int(r["sizes"][i]),
                    )
                )
        if kind == "full":
            obs = macro(tuned, "top1")
            shifted = shifted_macro(galleries, tuned, offsets)
            null_status = dict(
                observed=obs,
                selected_checkpoint_shift_p95=float(np.quantile(shifted, 0.95)),
                checkpoint_adjusted_shift_p95=float(np.quantile(null_max, 0.95)),
                checkpoint_adjusted_shift_p=float((1 + sum(null_max >= obs)) / (1 + len(null_max))),
            )
    axes[0].legend()
    fig.savefig(report / "validation_by_film.png", dpi=160)
    plt.close(fig)
    learning_curves(report, history, best_step, summary[0])
    for name, rows in (
        ("summary", summary),
        ("per_film", films),
        ("paired_differences", deltas),
        ("query_ranks", queries),
    ):
        write_rows(report / f"{name}.csv", rows)
    comparison = deltas[0]
    (report / "findings.md").write_text(
        f"# Tier A · New viewers of familiar movie moments\n\n"
        f"The selected checkpoint was update {best_step}. Full-film validation top-1 was {summary[0]['top1']:.2%}. "
        f"The paired gain over frozen heads was {100 * comparison['delta_top1']:+.2f} percentage points "
        f"(95% group bootstrap interval {100 * comparison['low']:+.2f} to {100 * comparison['high']:+.2f}).\n\n"
        "![Training and validation curves](learning_curves.png)\n\n"
        "Training accuracy uses up to four fixed windows per training recording. Validation accuracy uses all "
        "eligible validation queries. Each role's monitoring loss uses 16 fixed balanced batches.\n\n"
        "![Validation by film](validation_by_film.png)\n\n"
        "See paired_differences.csv for both galleries and both baselines, and result.json for the "
        "checkpoint-selection-adjusted circular timing control. Intervals describe validation groups on fixed films.\n"
    )
    (report / "result.json").write_text(json.dumps(dict(selected_step=best_step, **null_status), indent=2))


def main() -> None:
    """Launch the Tier A validation comparison on the execution host."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="seed-42")
    parser.add_argument("--reference", default="frozen-heads-30513254")
    parser.add_argument("--run", default="tier-a-seed42")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    print(f"Tier A report: {fit(env_path('STAGE1_DIR', 'data/stage1'), args)}")


if __name__ == "__main__":
    main()
