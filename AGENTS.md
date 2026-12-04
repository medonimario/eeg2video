> Guidance for autonomous coding agents
> Read this before writing, editing, or executing anything in this repo.

# Relevant commands

* Run the read-only Stage 0 audit from the repository root in the `eeg2video` conda environment using
  `PYTHONPATH=src python -m eeg2video.audit --output reports/stage0`. Choose a new output directory for a rerun.
  The audit reads `VIDEO_DATA_DIR` and `STIMULUS_DIR` from the environment or the repository-local `.env`.
  Only use trusted study exports because the MNE copies and NPZ channel metadata use pickle.

* Stage 1 uses `python -m eeg2video.prepare`, `python -m eeg2video.partition --seed 42`,
  `python -m eeg2video.vision --film 3 --device cuda` and `python -m eeg2video.verify`.
  Run a second partition with seed 43 for the leakage check. Use `--base-only` to verify before GPU extraction.
  See README.md for the conda setup, pinned model downloads with `hf download`, and LSF job submissions.
* Stage 2 runs `python -m eeg2video.probe extract`, then `python -m eeg2video.probe ridge` and
  `python -m eeg2video.probe isc`. See README.md for the pinned REVE checkpoint and cluster commands.
* Stage 3 frozen-head retrieval runs `python -m eeg2video.retrieval --device cuda` or
  `bsub < src/eeg2video/hpc/retrieval.lsf`. See README.md for report outputs and controls.
* Run the CPU Stage 3 baseline comparison with `bsub < src/eeg2video/hpc/ridge_controls.lsf`
  or `python -m eeg2video.ridge_control --runs RUN [RUN ...]`.
* Tier A fine-tuning runs `python -m eeg2video.finetune` or `bsub < src/eeg2video/hpc/finetune_a.lsf`.
  The Linux LSF wrapper uses `flock` to serialize resumptions. See README.md for checkpoints and outputs.
* Generate matched validation embedding maps with `python -m eeg2video.embedding_maps --tier-a RUN`
  or `TIER_A_RUN=RUN bsub < src/eeg2video/hpc/embedding_maps.lsf`. See README.md for the frozen-only option.
* Run the leave-one-film-out viewer centering ablation with `python -m eeg2video.centering` or
  `bsub < src/eeg2video/hpc/centering.lsf`. See README.md for the matched reference and reports.
* Run the fixed Tier A inference centering comparison with `python -m eeg2video.inference_centering --tier-a RUN`
  or `bsub < src/eeg2video/hpc/inference_centering.lsf`.
* Optional W&B tracking uses `wandb login --verify`, `WANDB_MODE=online|offline|disabled` and
  `wandb sync <offline-run-directory>`. See the cluster setup in README.md.
* The project uses `pip` for management of packages. This means:
  * To install packages, use `pip install <package-name>`.
  * To run Python scripts, use `python <script-name>.py`.
  * To run other commands related to Python, use `python <command>`.
* The project uses `pytest` for testing. To run tests, use `pytest tests/`.
* The project uses `ruff` for linting and formatting:
    * To format code, use `ruff format .`.
    * To lint code, use `ruff check . --fix`.
* The project uses `invoke` for task management. To see available tasks, refer to the `tasks.py` file.
* The project uses `pre-commit` for managing pre-commit hooks. To run all hooks on all files, use
    `pre-commit run --all-files`. For more information, refer to the `.pre-commit-config.yaml` file.

# Code style

* Follow existing code style.
* Keep line length within 120 characters.
* Use f-strings for formatting.
* Use type hints
* Do not add inline comments unless absolutely necessary.

# Documentation

* If the project has a `docs/` folder, update documentation there as needed.
* In this case the project will be using `mkdocs` for documentation. To build the docs locally, use
    `uv run mkdocs serve`
* Use existing docstring style.
* Ensure all functions and classes have docstrings.
* Use Google style for docstrings.
* Update this `AGENTS.md` file if any new tools or commands are added to the project.
