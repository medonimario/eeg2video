"""Train frozen EEG and video projection heads for familiar-film moment retrieval."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from torch import nn
from torch.nn import functional

from .audit import write_rows
from .cache import VISION_REV, env_path, file_hash, read_rows
from .probe import ALPHAS, REV, input_hashes
from .retrieval_metrics import Gallery, macro, paired_interval
from .tracking import log_result, log_step, track


class Data:
    """Validate Stage 1/2 provenance and join cached features by recording and moment."""

    def __init__(self, root: Path, partition: str, device: str) -> None:
        """Join verified caches on their stable recording and movie keys."""
        base, split = root / "base", root / "splits" / partition
        folder = root / "stage2" / partition / "features"
        self.meta = json.loads((folder / "metadata.json").read_text())
        if self.meta["inputs"] != input_hashes(base, split) or self.meta["revision"] != REV:
            raise ValueError("Stage 2 and Stage 1 cache, split, or encoder mismatch")
        self.rows = read_rows(folder / "rows.csv")
        assignments = [r for r in read_rows(split / "assignments.csv") if r["role"] in ("train", "val")]
        records = {r["recording_id"]: r for r in read_rows(base / "recordings.csv")}
        moments = {r["moment_id"]: r for r in read_rows(base / "moments.csv")}
        spec = json.loads((split / "split.json").read_text())
        for row, a in zip(self.rows, assignments, strict=True):
            rec = records[a["recording_id"]]
            m = moments[a["moment_id"]]
            if (
                any(row[k] != a[k] for k in ("recording_id", "role", "moment_id", "group"))
                or rec["participant"] != row["participant"]
                or rec["group"] != row["group"]
                or m["anchor"] != row["anchor"]
                or m["film"] != row["film"]
                or rec["film"] != m["film"]
                or spec["groups"][row["group"]] != row["role"]
                or int(m["film"]) in (spec["reserved_validation_film"], spec["reserved_test_film"])
            ):
                raise ValueError("Feature row does not match the partition")
        self.train = np.array([r["role"] == "train" for r in self.rows])
        known = {r["moment_id"] for r in self.rows if r["role"] == "train"}
        films = sorted({r["film"] for r in self.rows}, key=int)
        self.keys = []
        anchors = []
        vectors = []
        film_ids = {}
        self.vision_hashes = {}
        for film in films:
            path = root / "vision" / f"film-{film}"
            info = json.loads((path / "model.json").read_text())
            matrix = np.load(path / "targets.npy", mmap_mode="r")
            idx = read_rows(path / "index.csv")
            digest = file_hash(path / "targets.npy")
            if (
                info["revision"] != VISION_REV
                or info["cache_sha256"] != self.meta["inputs"]["cache.json"]
                or info["targets_sha256"] != digest
                or matrix.shape != (len(idx), 1408)
                or [int(r["row"]) for r in idx] != list(range(len(idx)))
                or [r["moment_id"] for r in idx] != [k for k, m in moments.items() if m["film"] == film]
            ):
                raise ValueError(f"Incompatible visual gallery for film {film}")
            self.vision_hashes[film] = digest
            before = len(self.keys)
            for i, r in enumerate(idx):
                key = r["moment_id"]
                if key in known:
                    if moments[key]["film"] != film:
                        raise ValueError("Wrong film in gallery")
                    self.keys.append(key)
                    vectors.append(matrix[i])
                    anchors.append(int(moments[key]["anchor"]))
            film_ids[film] = np.arange(before, len(self.keys))
            if anchors[before:] != list(range(len(self.keys) - before)):
                raise ValueError("Circular controls require contiguous familiar two-second moments from onset")
        lookup = {k: i for i, k in enumerate(self.keys)}
        if set(lookup) != known or len(lookup) != len(self.keys):
            raise ValueError("Missing or repeated visual gallery moment")
        self.truth = np.array([lookup[r["moment_id"]] for r in self.rows])
        v = np.stack(vectors)
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite visual features")
        self.center = v.mean(0)
        self.video = torch.as_tensor(v - self.center, device=device)
        self.targets = torch.as_tensor(self.truth, device=device)
        self.features = {}
        self.feature_hashes = {}
        for name in ("pretrained", "random", "binned"):
            path = folder / f"{name}.npy"
            x = np.load(path)
            if x.shape != (len(self.rows), 512) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {name} features")
            self.features[name] = x
            self.feature_hashes[name] = file_hash(path)
        self.eeg = torch.as_tensor(self.features["pretrained"], device=device)
        self.galleries = {}
        row_films = np.array([r["film"] for r in self.rows])
        for role, mask in (("train", self.train), ("val", ~self.train)):
            self.galleries[role] = [
                Gallery(self.rows, np.flatnonzero(mask & (row_films == film)), ids, self.truth, np.asarray(anchors))
                for film, ids in film_ids.items()
            ]


def selected_checkpoint(run: Path, data: Data, tuned: bool) -> tuple[dict, dict]:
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


class Sampler:
    """Balance film counts and sample unique moments, then one eligible EEG observation per moment."""

    def __init__(self, galleries: list[Gallery], size: int, seed: int) -> None:
        """Index all eligible observations of each moment in this role."""
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.pools = []
        for g in galleries:
            self.pools.append([g.indices[g.truth == i] for i in range(len(g.ids)) if np.any(g.truth == i)])
        if size < 2 or any(len(p) < math.ceil(size / len(galleries)) for p in self.pools):
            raise ValueError("Insufficient unique moments for the balanced contrastive batch")

    def draw(self) -> np.ndarray:
        """Return distinct paired row indices for one contrastive batch."""
        n = len(self.pools)
        order = self.rng.permutation(n)
        rows = []
        for j, k in enumerate(order):
            pool = self.pools[k]
            for i in self.rng.choice(len(pool), self.size // n + int(j < self.size % n), replace=False):
                rows.append(self.rng.choice(pool[i]))
        return np.asarray(rows)


class Heads(nn.Module):
    """Paper EEG residual MLP, visual linear projection, and bounded trainable logit scale."""

    def __init__(self) -> None:
        """Initialize both projections independently of the frozen encoders."""
        super().__init__()
        self.linear = nn.Linear(512, 512)
        self.residual = nn.Sequential(nn.GELU(), nn.Linear(512, 512), nn.Dropout(0.5))
        self.norm = nn.LayerNorm(512)
        self.vision = nn.Linear(1408, 512)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project and L2-normalize pooled EEG embeddings."""
        x = self.linear(x)
        return functional.normalize(self.norm(x + self.residual(x)), dim=-1)

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> tuple:
        """Compute student logits and frozen pre-projection teacher targets."""
        logits = self.log_scale.clamp(max=math.log(100)).exp() * (
            self.encode(x) @ functional.normalize(self.vision(v), dim=-1).T
        )
        u = functional.normalize(v, dim=-1)
        teacher = (torch.eye(len(v), device=v.device) + (u @ u.T / 0.05).softmax(dim=1)) * 0.5
        return logits, teacher


def objective(logits: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Cross-entropy in both retrieval directions using the paper's transposed pair weights."""
    return -0.5 * (teacher * (logits.log_softmax(1) + logits.log_softmax(0))).sum() / len(teacher)


def lr_at(step: int, total: int) -> float:
    """Warm up for five eleven-update epochs, then cosine decay on the reference epoch clock."""
    epoch = (step - 1) // 11 + 1
    epochs = math.ceil(total / 11)
    if epoch <= 5:
        return 1e-4 * epoch / 5
    progress = (epoch - 5) / (epochs - 5)
    return 1e-6 + (1e-4 - 1e-6) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def head_scores(model: Heads, x: torch.Tensor, v: torch.Tensor, galleries: list[Gallery]) -> list[np.ndarray]:
    """Score only the chronological candidate gallery of the query's own film."""
    model.eval()
    visual = functional.normalize(model.vision(v), dim=-1)
    return [(model.encode(x[g.indices]) @ visual[g.ids].T).cpu().numpy() for g in galleries]


def evaluate(galleries: list[Gallery], scores: list[np.ndarray], quarter: bool = False) -> list[dict]:
    """Evaluate every query against the same candidate set used by competing models."""
    return [g.evaluate(s, quarter) for g, s in zip(galleries, scores, strict=True)]


def ridge_scores(data: Data, feature: str = "binned", alphas: tuple = ALPHAS) -> tuple:
    """Fit EEG-feature-to-centered-video ridge using train-only sufficient statistics."""
    x = data.features[feature][data.train].astype(float)
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-10] = 1
    x = (x - mean) / std
    ids = data.truth[data.train]
    v = data.video.cpu().numpy().astype(float)
    target_mean = np.average(v, axis=0, weights=np.bincount(ids, minlength=len(v)))
    sums = np.zeros((len(v), 512))
    np.add.at(sums, ids, x)
    d, basis = eigh(x.T @ x)
    rhs = basis.T @ (sums.T @ (v - target_mean))
    best = -1
    grid = []
    galleries = data.galleries["val"]
    eval_x = [((data.features[feature][g.indices] - mean) / std) @ basis for g in galleries]
    for alpha in alphas:
        weights = rhs / (np.maximum(d, 0)[:, None] + alpha)
        scores = []
        for g, z in zip(galleries, eval_x, strict=True):
            pred = z @ weights + target_mean
            vis = v[g.ids]
            scores.append(
                (pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12))
                @ (vis / np.maximum(np.linalg.norm(vis, axis=1, keepdims=True), 1e-12)).T
            )
        acc = macro(evaluate(galleries, scores), "top1")
        grid.append(dict(alpha=alpha, val_top1=acc))
        if acc > best:
            best = acc
            best_scores = scores
            best_alpha = alpha
    return best_scores, best_alpha, grid


def sanity(data: Data, batch: np.ndarray, device: str) -> dict:
    """Check gallery identity and memorize a small training-only batch with independent heads."""
    unit = functional.normalize(data.video, dim=-1)
    diagonal = (unit * unit).sum(1)
    if (diagonal < 0.99).any() or ((unit @ unit.T).amax(1) - diagonal > 1e-5).any():
        raise ValueError("Visual self-retrieval failed")
    batch = batch[: min(12, len(batch))]
    model = Heads().to(device)
    model.eval()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, v = data.eeg[batch], data.video[data.targets[batch]]
    for i in range(101):
        logits, teacher = model(x, v)
        loss = objective(logits, teacher)
        acc = (logits.argmax(1) == torch.arange(len(x), device=device)).float().mean().item()
        if i == 0:
            initial = acc
        if acc == 1 or i == 100:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    if acc < 0.9:
        print(f"Tiny-batch diagnostic reached {acc:.1%}; inspect before interpreting the run.", flush=True)
    return dict(self_gallery=True, tiny_train_examples=len(x), initial_accuracy=initial, final_accuracy=acc, steps=i)


def shifted_macro(galleries: list[Gallery], results: list[dict], offsets: list[np.ndarray]) -> np.ndarray:
    """Compute one equal-film validation top-1 score per jointly shifted replicate."""
    return np.mean([g.shifts(r["winners"], off) for g, r, off in zip(galleries, results, offsets, strict=True)], axis=0)


def train(data: Data, args: argparse.Namespace, run: Path, offsets: list[np.ndarray], tracker=None) -> tuple:
    """Optimize projection heads and select a checkpoint using validation within-film top-1."""
    samplers = {role: Sampler(g, args.batch_size, args.seed + i) for i, (role, g) in enumerate(data.galleries.items())}
    fixed = {role: [sampler.draw() for _ in range(16)] for role, sampler in samplers.items()}
    checks = sanity(data, fixed["train"][0], args.device)
    torch.manual_seed(args.seed)
    model = Heads().to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    history = []
    null_max = None
    best = -1
    chosen = None
    for step in range(args.steps + 1):
        if step:
            model.train()
            idx = samplers["train"].draw()
            x, v = data.eeg[idx], data.video[data.targets[idx]]
            opt.param_groups[0]["lr"] = lr_at(step, args.steps)
            logits, teacher = model(x, v)
            loss = objective(logits, teacher)
            opt.zero_grad()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if step % args.eval_every and step != args.steps and step % 275:
            continue
        model.eval()
        entry = dict(
            step=step,
            lr=opt.param_groups[0]["lr"] if step else 0,
            update_loss=loss.item() if step else None,
            gradient_norm=grad.item() if step else None,
        )
        with torch.no_grad():
            diag = fixed["train"][0]
            raw_v = data.video[data.targets[diag]]
            unit_v = functional.normalize(raw_v, dim=-1)
            log_q = (unit_v @ unit_v.T / 0.05).log_softmax(dim=1)
            entry["teacher_entropy"] = -(log_q.exp() * log_q).sum(1).mean().item()
            entry["student_scale"] = model.log_scale.clamp(max=math.log(100)).exp().item()
            entry["eeg_projection_variance"] = model.encode(data.eeg[diag]).var(dim=0).mean().item()
            entry["visual_projection_variance"] = (
                functional.normalize(model.vision(raw_v), dim=-1).var(dim=0).mean().item()
            )
            for role, g in data.galleries.items():
                entry[f"{role}_loss"] = np.mean(
                    [objective(*model(data.eeg[b], data.video[data.targets[b]])).item() for b in fixed[role]]
                )
                results = evaluate(g, head_scores(model, data.eeg, data.video, g))
                for metric in ("top1", "top5"):
                    entry[f"{role}_{metric}"] = macro(results, metric)
            if step and (step % 275 == 0 or step == args.steps):
                ckpt = run / f"step-{step}.pt"
                torch.save(dict(step=step, heads=model.state_dict(), visual_mean=torch.from_numpy(data.center)), ckpt)
                null = shifted_macro(data.galleries["val"], results, offsets)
                null_max = null if null_max is None else np.maximum(null_max, null)
                if entry["val_top1"] > best:
                    best = entry["val_top1"]
                    chosen = ckpt
        if not np.isfinite(entry["val_loss"] + entry["train_loss"]):
            raise ValueError("Nonfinite contrastive loss")
        log_step(tracker, step, entry)
        history.append(entry)
        write_rows(run / "report" / "history.csv", history)
        print(f"Step {step}: validation top-1 {entry['val_top1']:.2%}, loss {entry['val_loss']:.4f}", flush=True)
    state = torch.load(chosen, map_location=args.device, weights_only=True)
    model.load_state_dict(state["heads"])
    return model, state["step"], history, null_max, checks


def run_milestone(root: Path, args: argparse.Namespace) -> Path:
    """Run the validation milestone and publish compact metrics next to the model checkpoints."""
    if args.steps < 1 or args.eval_every < 1:
        raise ValueError("Steps and evaluation interval must be positive")
    data = Data(root, args.split, args.device)
    run = root / "stage3" / args.split / args.run
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=False)
    report = run / "report"
    report.mkdir()
    torch.manual_seed(args.seed)
    g = data.galleries["val"]
    rng = np.random.default_rng(args.seed)
    offsets = [rng.integers(max(1, math.ceil(len(f.ids) / 4)), 1 + math.floor(len(f.ids) * 0.75), size=2000) for f in g]
    config = dict(
        **vars(args),
        encoder=REV,
        vision=VISION_REV,
        inputs=data.meta["inputs"],
        vision_hashes=data.vision_hashes,
        feature_hashes=data.feature_hashes,
        torch=str(torch.__version__),
        teacher_temperature=0.05,
        alpha=0.5,
        start_logit_scale=1 / 0.07,
        max_scale=100,
        dropout=0.5,
        optimizer="Adam",
        weight_decay=0,
        peak_lr=0.0001,
        end_lr=0.000001,
        warmup_steps=55,
        gradient_clip=1,
        checkpoint_every=275,
        select="validation macro within-film top-1; earliest trained checkpoint on ties",
        time_control="four equal-duration quarters",
        shift_draws=2000,
        bootstrap_groups=2000,
        train_rows=int(data.train.sum()),
        val_rows=int((~data.train).sum()),
        training_moments=len(data.keys),
        films={f.film: len(f.ids) for f in g},
        within_film_alternatives_per_query=[args.batch_size // len(g) - 1, math.ceil(args.batch_size / len(g)) - 1],
        role_groups={role: len({r["group"] for r in data.rows if r["role"] == role}) for role in ("train", "val")},
    )
    (report / "config.json").write_text(json.dumps(config, indent=2))
    with track(run, "frozen-heads", config) as tracker:
        complete_run(data, args, run, offsets, tracker)
        log_result(tracker, report)
    return report


def complete_run(data: Data, args: argparse.Namespace, run: Path, offsets: list[np.ndarray], tracker) -> None:
    """Train frozen heads and export the validation comparisons."""
    from .retrieval_report import make_figures

    report = run / "report"
    g = data.galleries["val"]
    model, best, history, null_max, checks = train(data, args, run, offsets, tracker)
    trained = head_scores(model, data.eeg, data.video, g)
    torch.manual_seed(args.seed)
    floor = head_scores(
        Heads().to(args.device), torch.as_tensor(data.features["random"], device=args.device), data.video, g
    )
    ridge, alpha, grid = ridge_scores(data)
    write_rows(report / "ridge_grid.csv", grid)
    byfilm = []
    byquery = []
    summary = []
    deltas = []
    nulls = []
    for quarter in (False, True):
        kind = "quarter" if quarter else "full"
        models = {}
        for name, scores in (("aligned", trained), ("binned_ridge", ridge), ("random_floor", floor)):
            results = evaluate(g, scores, quarter)
            models[name] = results
            summary.append(
                dict(model=name, gallery=kind, **{k: macro(results, k) for k in ("top1", "top5", "chance", "chance5")})
            )
            for film, res, off in zip(g, results, offsets, strict=True):
                shifted_p95 = None if quarter else float(np.quantile(film.shifts(res["winners"], off), 0.95))
                byfilm.append(
                    dict(
                        model=name,
                        gallery=kind,
                        film=film.film,
                        queries=len(film.rows),
                        candidates_min=int(min(res["sizes"])),
                        candidates_max=int(max(res["sizes"])),
                        hits=int((res["ranks"] == 1).sum()),
                        shifted_p95=shifted_p95,
                        **{k: res[k] for k in ("top1", "top5", "median", "chance", "chance5")},
                    )
                )
                for i, row in enumerate(film.rows):
                    pred = data.keys[film.ids[res["winners"][i]]]
                    byquery.append(
                        dict(
                            model=name,
                            gallery=kind,
                            participant=row["participant"],
                            group=row["group"],
                            film=film.film,
                            moment_id=row["moment_id"],
                            predicted=pred,
                            rank=int(res["ranks"][i]),
                            candidates=int(res["sizes"][i]),
                        )
                    )
            if not quarter:
                null = shifted_macro(g, results, offsets)
                nulls.append(
                    dict(
                        model=name,
                        mean=float(null.mean()),
                        p95=float(np.quantile(null, 0.95)),
                        p=(1 + np.sum(null >= macro(results, "top1"))) / (len(null) + 1),
                    )
                )
                if name == "aligned":
                    write_rows(
                        report / "shift_draws.csv",
                        [
                            dict(draw=i, selected_checkpoint=n, best_over_checkpoints=m)
                            for i, (n, m) in enumerate(zip(null, null_max, strict=True))
                        ],
                    )
        for name in ("binned_ridge", "random_floor"):
            diff, lo, hi = paired_interval(g, models["aligned"], models[name], args.seed)
            deltas.append(dict(gallery=kind, baseline=name, delta_top1=diff, low=lo, high=hi))
    write_rows(report / "summary.csv", summary)
    write_rows(report / "per_film.csv", byfilm)
    write_rows(report / "query_ranks.csv", byquery)
    write_rows(report / "paired_differences.csv", deltas)
    write_rows(report / "timing_null.csv", nulls)
    observed = summary[0]["top1"]
    status = dict(
        selected_step=best,
        ridge_alpha=alpha,
        sanity=checks,
        checkpoint_adjusted_shift_p95=float(np.quantile(null_max, 0.95)),
        checkpoint_adjusted_shift_p=float((1 + np.sum(null_max >= observed)) / (len(null_max) + 1)),
    )
    make_figures(report, history, summary, byfilm, best, status)
    (report / "result.json").write_text(json.dumps(status, indent=2))
    print(f"Copy the completed validation report from {report}", flush=True)


def main() -> None:
    """Run one frozen-head Stage 3 experiment from the Stage 1 and Stage 2 caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="seed-42")
    parser.add_argument("--run", default="frozen-heads")
    parser.add_argument("--steps", type=int, default=4400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run_milestone(env_path("STAGE1_DIR", "data/stage1"), args)


if __name__ == "__main__":
    main()
