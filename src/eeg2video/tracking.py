"""Optional Weights & Biases logging for frozen-head and fine-tuned retrieval."""

import csv
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def track(run_dir: Path, stage: str, config: dict, resume: bool = False) -> Iterator:
    """Open one opt-in W&B run and preserve its online identity across LSF allocations."""
    mode = os.getenv("WANDB_MODE", "disabled").lower()
    if mode == "disabled":
        yield None
        return
    if mode not in ("online", "offline"):
        raise ValueError("Use online, offline or disabled for WANDB_MODE")
    import wandb

    folder = Path(os.getenv("WANDB_DIR") or run_dir / "tracking")
    folder.mkdir(parents=True, exist_ok=True)
    identity = run_dir / "wandb-id.json"
    project = os.getenv("WANDB_PROJECT") or "eeg2video"
    entity = os.getenv("WANDB_ENTITY") or None
    if resume and identity.exists():
        saved = json.loads(identity.read_text())
        if (saved["project"], saved["entity"]) != (project, entity):
            raise ValueError("W&B project or entity differs from the original run")
        run_id = saved["id"]
    else:
        run_id = uuid4().hex[:12]
        identity.write_text(json.dumps(dict(id=run_id, project=project, entity=entity)))
    offline_segment = resume and mode == "offline"
    with wandb.init(
        project=project,
        entity=entity,
        name=run_dir.name,
        group=f"{stage}-{config['split']}",
        job_type=stage,
        mode=mode,
        dir=str(folder),
        id=uuid4().hex[:12] if offline_segment else run_id,
        resume="allow" if mode == "online" else None,
        config={**{k: v for k, v in config.items() if isinstance(v, (str, int, float, bool))}, "experiment_id": run_id},
        save_code=False,
    ) as run:
        run.define_metric("optimizer_step")
        run.define_metric("*", step_metric="optimizer_step")
        if mode == "online":
            print(f"W&B dashboard: {run.url}", flush=True)
        else:
            print(f"W&B offline directory: {Path(run.dir).parent}", flush=True)
        yield run


def log_step(run, step: int, values: dict) -> None:
    """Log a completed optimizer step once, including after a checkpoint replay."""
    if run is not None and step >= run.step:
        run.log(
            {"optimizer_step": step, **{k: v for k, v in values.items() if v is not None and k != "step"}},
            step=step,
            commit=True,
        )


def log_result(run, report: Path) -> None:
    """Publish aggregate endpoint metrics for workspace comparisons."""
    if run is None:
        return

    with (report / "summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            for metric in ("top1", "top5"):
                run.summary[f"final/{row['model']}/{row['gallery']}/{metric}"] = float(row[metric])
    for key, value in json.loads((report / "result.json").read_text()).items():
        if isinstance(value, (int, float)):
            run.summary[f"final/{key}"] = value
