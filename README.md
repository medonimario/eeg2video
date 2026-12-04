# EEG to video retrieval

Stage 0 audits the engagement dataset. Stage 1 prepares aligned EEG, visual and audio features for films 3–10. The working assumption is that the reported photodiode-corrected onset corresponds to movie time zero. The cache drops EEG beyond the jointly supported duration **before resampling**. Original recordings and trigger coordinates are preserved. Film 0 is the practice trial.

## Set up a fresh cluster checkout

Run these commands from the cloned repository on a host with network access. Use Python 3.11 and a virtual environment on a writable shared volume accessible from the compute nodes. Replace the example venv path below with your own. If the environment already exists, activate it and skip creation.

```bash
python3.11 -m venv /shared/project/venvs/eeg2video
source /shared/project/venvs/eeg2video/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cp .env.example .env
```

The two exports let Python run directly from the checkout. Repeat them from the repository root in each new interactive shell. The LSF wrappers set them automatically.

Edit the four paths in `.env` for the cluster before submitting. The EEG root contains `solo_condition/` and `together_condition/`. The stimulus root contains `counterbalance_a/` and `counterbalance_b/`, including their configuration CSVs and MP4s. Point `STAGE1_DIR` and `HF_HUB_CACHE` at two writable directories on the shared data volume, for example `/shared/project/stage1` and `/shared/project/model-weights`. Every CPU and GPU job can then reuse the same files. Each host has its own ignored `.env`. The Python environment can be checked with `python -m pip check`. To run the tests, install `requirements_dev.txt` and run `pytest tests/`.

Allow about **6 GB** in `STAGE1_DIR` for prepared data. Stage 1's pinned downloads in `HF_HUB_CACHE` total **4.14 GB** (3.85 GiB). V-JEPA-2 accounts for almost all of that. The REVE electrode-position bank uses 14.3 kB including its config. The later EEG encoding stage adds about 277 MB for REVE-base, bringing the checkpoint total to about **4.42 GB**. These are file sizes for one revision of each model. [REVE-base file listing](https://huggingface.co/brain-bzh/reve-base/tree/main)

On the login node, export the settings from the edited `.env` so the `hf` command uses the same cache as the project. Run the two pinned downloads once, then enable offline mode for the submitted jobs. On a fresh account, Hugging Face otherwise defaults to `~/.cache/huggingface/hub`.

```bash
set -a
. ./.env
set +a
unset HF_HUB_OFFLINE
export HF_XET_CACHE="${HF_HUB_CACHE:?Set HF_HUB_CACHE in .env}/xet"
hf download brain-bzh/reve-positions config.json model.safetensors --revision befa5b57a455b77cf302daf610c2e9ed8140bace
hf download facebook/vjepa2-vitg-fpc64-384 config.json model.safetensors --revision 12ca91694b230e0d4b5b0078af6f4ae1d51e933d
```

If sourcing `.env` fails, create it from `.env.example` and edit its paths before downloading. If `hf` reports a missing Python module at startup, reinstall the requirements with dependency resolution enabled and run `python -m pip check`.

For a cluster without Hub access, run the two downloads on a connected machine with `HF_HUB_CACHE` set to a dedicated local directory. Copy both complete `models--*` directories into the cluster's `HF_HUB_CACHE` with `rsync -a` to preserve the snapshot symlinks and their blobs. After both downloads or transfers succeed, run `export HF_HUB_OFFLINE=1` in the cluster submission shell.

## Run Stage 1 on LSF

Submit from the repository root with the `eeg2video` environment active. The CPU job reads the audited data, prepares the cache, creates the development partition and a second partition for validation of the splitting code, and checks both. If `reports/stage0/` is missing on a fresh clone, the job runs the audit first. This requires the trusted MNE pickle exports alongside the NPZs. Alternatively, copy the completed Stage 0 audit to the cluster and set `AUDIT_DIR` to its directory. Stage 1 checks the NPZ signals, trigger bounds and movie signatures against the audit.

```bash
mkdir -p outputs errors
bsub < src/eeg2video/hpc/prepare.lsf
```

After the CPU job succeeds, submit the sequential GPU job. One V100 processes films 3–10 in order. The three-hour limit covers the whole job. Resubmitting skips films with a published model.json. When all eight films finish, run the final verification on a CPU node with access to the original data.

```bash
bsub < src/eeg2video/hpc/vision.lsf
# After the job completes, on the CPU node
python -m eeg2video.verify
```

A completed film is published independently. To retry a failed film, run `python -m eeg2video.vision --device cuda --film ID` on a GPU node. A new data version or preprocessing policy needs a fresh `STAGE1_DIR`. New partitions can reuse the existing cache. CPU and GPU commands operate on the execution host's paths. No checkpoint training is performed in Stage 1.

## Prepared data

| Location under `STAGE1_DIR` | Contents |
| --- | --- |
| `base/eeg/` | One continuous float32 array in microvolts per finite participant–film recording, in BioSemi64 order. Signals are trimmed at the common end, transposed, and polyphase-resampled from 256 to 200 Hz. Trailing partial windows remain available in the continuous cache. |
| `base/channels.json`, `base/positions.npy` | Ordered electrode names and the matching 64 × 3 coordinates from the official pinned REVE position bank. |
| `base/frames/`, `base/moments.csv` | Per-frame presentation timestamps, luminance, RMS contrast and Farnebäck motion energy. Probe values use the frame on screen at onset. Motion is mean optical-flow magnitude in pixels per frame at 160-pixel width. Frame zero has motion value zero. Moment rows store the actual frame support for probes and the teacher. |
| `base/audio/`, `base/media.csv` | Configuration-specific mixed-soundtrack RMS at 100 Hz, with valid-bin masks. Recordings reference the audio stream hash. |
| `base/recordings.csv`, `base/windows.csv` | Source and cached signal hashes, original triggers, half-open native and resampled bounds, stable movie-moment keys, exclusions and QC. Each single-viewer window is 64 × 400. |
| `base/census.csv`, `base/cache.json` | Counts by film, setup and noise level, plus cache and input fingerprints. |
| `vision/film-ID/` | One uncentered 1,408-D V-JEPA-2 target per unique movie moment, with a row index, source revision and output hash. |
| `splits/seed-42/` | Viewer-group assignments and training-only clipping statistics. Seed 43 checks that the same data can support a different partition. |

**Default eligibility.** The primary split omits the previously flagged `solo11_A_1`, the two provisional paired viewers (`pair4_together_A_4_p2` and `pair9_together_A_9_p2`), and film 10 for `solo31_B_1` because its provenance is uncertain. Valid partners and the latter viewer's other films remain eligible. Finite flagged recordings are retained in the continuous cache. The initial gross-artifact screen flags a two-second window if any channel has an absolute sample or single-sample jump above 200 µV, or a within-window standard deviation below 0.01 µV. Flags preserve the original movie timeline.

**Visual target.** Four frames are sampled at 0.25, 0.75, 1.25 and 1.75 seconds into each window. Each RGB frame is resized bilinearly to a 438-pixel short edge, center-cropped to 384, and normalized with the checkpoint's ImageNet statistics. The frozen encoder treats each frame as a single-image input (duplicated internally for its two-frame tubelet). Spatial tokens are averaged per frame, then the four frame vectors are averaged. This is our explicit sampling choice for the paper's frame-to-window target. A future model fits the target mean using training moments. [V-JEPA-2 checkpoint](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384)

**Partitions and model inputs.** The first task holds out viewers, stratified by solo/together and A/B. A dyad stays in one role. Six development films are available in all three roles. Films 6 and 9 are reserved for later film validation and test, respectively. All eight titles are present in the base cache. Changing the seed or using `python -m eeg2video.partition --seed 42 --fold 0` creates a separate partition. Five-fold rotation accepts indices 0–4. Use `--validation-film` and `--test-film` to reserve different titles in a separately named partition. The fitted mean and standard deviation use only eligible training samples. `normalize_window` clips at ±15 training-channel standard deviations, reports the clipped fraction, then z-scores each channel over the current window.

## Run individual steps

```bash
python -m eeg2video.audit --output reports/stage0
python -m eeg2video.prepare --audit reports/stage0
python -m eeg2video.partition --seed 42
python -m eeg2video.partition --seed 43
python -m eeg2video.verify --base-only
python -m eeg2video.vision --device cuda
python -m eeg2video.verify
```

The final check verifies signal and feature fingerprints, every EEG-window-to-target join, two group partitions, and the indices and contents of all embedding galleries. It also rebuilds one EEG interval per film from its source and checks the on-screen frame against its cached luminance.

## Stage 2 · Frozen EEG probes and intersubject similarity

Use the verified Stage 1 cache and the existing Python 3.11 venv. From the checkout root, activate the venv and run the following on a download-capable host. An offline cluster can receive the complete pinned model cache entry with the same transfer procedure as Stage 1. REVE-base adds about 277 MB. Its two Python files implement the encoder and configuration.

```bash
source /work3/s204684/Thesis/eeg2video/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
set -a
. ./.env
set +a
export HF_XET_CACHE="${HF_HUB_CACHE:?Set HF_HUB_CACHE in .env}/xet"
export HF_MODULES_CACHE="$HF_HUB_CACHE/python-modules"
unset HF_HUB_OFFLINE
hf download brain-bzh/reve-base config.json configuration_reve.py modeling_reve.py model.safetensors \
  --revision 33841986f6cc1438d9dcdbca5a2137d60f6007d9
```

Stage 1 downloaded V-JEPA-2 and the REVE electrode-position bank. Stage 2 adds the REVE-base EEG encoder once. If its pinned snapshot is already cached, the Hub reuses the files. Both jobs run offline and load the repository-local cluster `.env`.

Copy `ridge.lsf` and `isc.lsf` into `src/eeg2video/hpc/` on the cluster. From the checkout root, submit the ridge job first. It extracts shared features on one GPU, skips extraction if the completed feature cache exists, and fits the ridge probes in the same allocation. After it succeeds, submit the CPU job for the ISC comparison.

```bash
mkdir -p outputs errors
bsub < src/eeg2video/hpc/ridge.lsf
# After the first job succeeds
bsub < src/eeg2video/hpc/isc.lsf
```

Outputs are under `$STAGE1_DIR/stage2/seed-42/`. Supply the same `--split NAME` to each step for another Stage 1 partition. The default uses train and validation viewers on the six development films. Test viewers and reserved films stay available for later evaluation.

* **features/** holds one keyed row per eligible viewer-window and three 512-dimensional feature matrices. The pretrained and seed-42 random encoders share the released REVE-base architecture and the same Stage 1 normalization and electrode positions. Both run frozen. The readout averages the 64 electrode × 2 patch tokens. With the released 200-sample patch and 20-sample overlap, the two complete patches span samples 0–379 of the 400-sample normalized window. The direct EEG baseline averages eight successive 250 ms bins on each channel. [Pinned model source](https://huggingface.co/brain-bzh/reve-base/tree/33841986f6cc1438d9dcdbca5a2137d60f6007d9)
* **ridge/** predicts raw onset luminance, contrast and motion with an intercept and training-standardized features. A cubic normalized-movie-time baseline measures predictable trends. For each model and target, six ridge penalties compete on validation Pearson correlation, calculated within each viewer and film, averaged across viewers then equally across films. Inspect `probe.png`, `summary.csv` and the viewer-level `scores.csv`. In `paired_differences.csv` positive values favor pretrained REVE. Intervals use 2,000 paired solo/dyad group bootstraps across the fixed films. They are descriptive validation intervals after penalty selection. The shifted comparison scores the same predictions against one reproducible circular target shift per film.
* **isc/** compares two similarity curves per film on validation viewers. CorrCA uses all matching training pairs, raw cached µV demeaned within each window, and 10% within-covariance shrinkage. For each validation window, average pairwise Pearson correlations of projected EEG separately for components 1–3. Average pairwise REVE cosines for the same viewers after subtracting each viewer’s mean embedding over their eligible development windows. This centering uses the whole validation viewer record for a descriptive ISC analysis only. All available viewer pairs, including co-viewing partners, contribute. `windows.csv` gives the raw curves, timestamps, viewer and pair counts, so peaks can be located with their coverage. `isc.png` overlays standardized cosine and component 1 for each film. `agreement.csv` gives one Pearson correlation per film and component, with an exploratory one-sided circular-shift reference preserving the two-second grid and requiring at least 80% overlap. Treat component 1 as the primary comparison. A correlation describes common fluctuations and can reflect shared audio or visual responses.

**Stage decision.** Read the validation differences for each target against binned EEG, random REVE and the shifted control, then inspect consistency across viewers and films. An advantage over random REVE supports a contribution from pretrained weights. An advantage over binned EEG supports using the encoder for that target. The ISC comparison addresses shared responses separately. This first run measures familiar-film visual probing before contrastive training.

## Stage 3 · Single-viewer retrieval within familiar films

From the repository root, copy `src/eeg2video/hpc/retrieval.lsf` into the same location on the cluster and submit one sequential GPU job. The cluster checkout needs the Stage 3 Python modules. Use the existing environment, cluster `.env`, verified Stage 1 galleries and completed Stage 2 feature cache. The run reads the cached pretrained, random and binned EEG matrices and the V-JEPA-2 target matrices offline. Test viewers and reserved films stay out of training and model selection.

```bash
mkdir -p outputs errors
bsub < src/eeg2video/hpc/retrieval.lsf
```

The Python entry point is `python -m eeg2video.retrieval --split seed-42 --run frozen-heads --device cuda`. The LSF wrapper supplies a fresh run name for every submission. After success, copy the **entire report directory** from `$STAGE1_DIR/stage3/seed-42/frozen-heads-JOBID/report/`. The adjacent `step-*.pt` files contain the projection heads, learned logit scale and training visual mean. Retain them on the cluster for subsequent evaluation. A completed report ends with `result.json`.

| Copied file | What it shows |
|---|---|
| `findings.md`, `config.json`, `result.json` | Portable reading guide, input fingerprints, hyperparameters, preflight checks, selected step and circular-shift reference |
| `learning_curves.png`, `history.csv` | Train and validation soft-target loss, within-film top-1 and top-5 accuracy from initialization onward, plus learning rate and logged optimizer diagnostics |
| `validation_by_film.png`, `summary.csv`, `per_film.csv` | Full-film and same-quarter retrieval for trained heads, binned EEG ridge and the untrained random floor. Includes applicable gallery sizes, uniform chance, hit counts and ranks |
| `query_ranks.csv`, `paired_differences.csv` | Actual and predicted moment, exact rank per validation query, and paired top-1 gains with 2,000 acquisition-group bootstrap intervals |
| `ridge_grid.csv`, `timing_null.csv`, `shift_draws.csv` | Baseline selection and structured timing controls, including the null distribution after maximizing across the eligible head checkpoints |

**Reference settings.** Each normalized 512-D output is computed by a trainable EEG or visual projection. The EEG path is linear 512→512, residual GELU/linear/dropout (0.5), then LayerNorm and L2 normalization. The visual path subtracts one global 1,408-D mean over unique training moments, applies a 1,408→512 linear layer and L2-normalizes. The symmetric contrastive objective mixes the exact match and centered frozen teacher distribution equally at teacher temperature 0.05. Student logit scale starts at 1/0.07 and is capped at 100. Single-precision Adam uses zero weight decay, batch 64, gradient-norm cap 1, and 4,400 updates. The reference epoch is 11 updates; LR warms up over five such epochs to 0.0001 and follows a cosine decay to 0.000001. Save every 275 updates and at the final update. These settings follow the paper’s pretrained run. [Figure 1 and Appendix B](https://arxiv.org/html/2610.09287v1)

**Study-specific choices.** Freeze both encoders and train only the two heads. Balance the six films within each batch, sample distinct moments without replacement, then draw one eligible training viewer-window for each. On the nonoverlapping grid this excludes all off-diagonal same-film matches closer than two seconds. Use identical deterministic monitoring batches at each evaluation, 16 per role, with dropout disabled. Every 55 updates evaluate top-1 and top-5 on the complete within-film galleries for both roles. Select the earliest saved trained checkpoint attaining the highest validation macro top-1. The quarter diagnostic restricts alternatives to the same quarter of the film; the model receives no timestamp.

The ridge baseline fits training-standardized 64-channel × eight-bin EEG features to the same centered visual targets, including an intercept. Select its penalty from the Stage 2 grid by validation within-film top-1. The untrained floor uses frozen random-REVE features and freshly initialized projection heads. For each of 2,000 timing draws, shift labels by one shared circular offset per film (between a quarter and three-quarters of its timeline), keeping rankings fixed. The head-model null repeats checkpoint selection for each draw. Bootstrap differences describe validation-group variability on these fixed films after tuning. Scores weight windows within viewer, then viewers within acquisition group, then groups and films equally.

### Stage 3 CPU ridge controls

Submit `bsub < src/eeg2video/hpc/ridge_controls.lsf` from the cluster checkout root after copying the wrapper. It compares both completed training seeds on split 42 with two linear readouts, one using the exact frozen REVE vectors supplied to the contrastive heads and one using binned EEG. Both use the same training-only predictor scaling, centered visual targets, cosine ranking and original ridge grid extended through 100,000 and 1,000,000. Select each penalty by full-film validation top-1 and reuse it for the quarter gallery. The two saved contrastive runs supply their original query ranks.

Copy `$STAGE1_DIR/stage3/seed-42/ridge-controls-JOBID/report/` after success. Read `result.json` for selected penalties and `paired_differences.csv` for top-1 gains in proportion units with 95% paired validation-group bootstrap intervals. The pretrained-REVE ridge comparison measures the combined effect of the contrastively trained nonlinear EEG head and learned video projection relative to linear regression. The grid and per-film tables provide the underlying scores.

## Fine-tuning REVE · generalization tiers

| Tier | Who and what is held out | Evaluation question |
|---|---|---|
| A · Familiar moments, new viewers (implemented) | Seed-42 acquisition groups; the same moments of films 3, 4, 5, 7, 8 and 10 occur across roles. | Does training the EEG encoder improve the frozen-head benchmark for new viewers? |
| B · New moments in familiar films | Hold out contiguous movie-time blocks across **all** viewers, with guard intervals for signal and target support. Start with familiar viewers. | Can the model retrieve intervals absent from training inside a known film? |
| C · New film, familiar viewers | Train on the six development titles, validate film transfer on film 6, evaluate film 9 with viewers represented in training. | Can the locked model rank moments inside a completely new film? |
| D · New film and new viewers | Apply the Tier C checkpoint to reserved viewers on the reserved film, using its fixed training statistics and projections. | Does zero-shot transfer survive both changes at once? |

**Tier A.** The default run uses the exact Stage 3 training/validation assignments (49/14 viewers, 24,848/7,154 windows). Seed 42 initializes fresh projection heads and reproduces the matched sampler. Initialize REVE from the released checkpoint and backpropagate through the entire encoder. Inputs are the Stage 1 EEG windows with the original split-specific clipping and within-window normalization. The frozen V-JEPA-2 gallery, training visual mean, soft-target objective, dropout, batch 64 and 4,400-step schedule follow the frozen run. The two Adam groups have peak rates of 0.0001 for the heads and **0.00001 for REVE**, a conservative choice for adapting pretrained weights. Encoder activation checkpointing in groups of four windows retains all 64 candidates in one loss.

**Cluster run.** Copy `src/eeg2video/hpc/finetune_a.lsf` into the cluster checkout. The job uses the existing venv and shared offline REVE-base checkpoint, the Stage 1 cache, Stage 2 feature metadata and the saved seed-42 frozen run `frozen-heads-30513254/report/`. Submit from the checkout root.

```bash
mkdir -p outputs errors
bsub < src/eeg2video/hpc/finetune_a.lsf
```

The wrapper requests one V100 and 12 hours. Actual runtime depends on the node. Training state (model, optimizer, random generators and sampler) is saved atomically every 55 updates on the shared data volume. For an interrupted job, submit `RESUME_RUN=tier-a-ORIGINAL_JOBID bsub < src/eeg2video/hpc/finetune_a.lsf`. Resubmission uses the same run directory. Best-so-far selection checkpoints and the latest recovery checkpoint live outside the copy-back report; allow several GB for them. The normalized EEG windows occupy about 3.3 GB of host RAM.

**Copy back** `$STAGE1_DIR/finetune/tier-a/seed-42/tier-a-JOBID/report/` when `result.json` appears. Start with `findings.md`, `learning_curves.png`, `validation_by_film.png` and `paired_differences.csv`. Every 275 updates (and at the final update), evaluate all validation queries and both roles' fixed loss batches. Training accuracy uses a fixed sample of up to four windows per training recording to limit encoder passes. The full-film validation checkpoint rule matches the frozen run. The report compares selected full-film and same-quarter ranks with the original matched frozen predictions and the tuned binned-EEG ridge (alpha 100,000), including paired group-bootstrap intervals and a checkpoint-adjusted circular null. Test viewers remain reserved until model selection is complete. A consistent validation gain over the frozen heads is the reason to carry fine-tuning forward.

### Live tracking on the cluster with Weights & Biases

The frozen-head and Tier A jobs support W&B. Choose the same project and entity to compare runs across seeds and learning rates. The existing LSF scripts already export the repository-local `.env` to Python. Tracking defaults to `disabled`. A process that already started uses the code and settings loaded when it launched.

1. On a network-enabled **cluster login node**, update the checkout, activate the same venv used by LSF, install the updated requirements, and authenticate interactively once under your cluster account. Paste your W&B API key at the prompt. Login-node authentication is available to jobs that share your home directory.

   ```bash
   source /work3/s204684/Thesis/eeg2video/bin/activate
   python -m pip install --no-cache-dir -r requirements.txt
   wandb login --verify
   ```

2. Add these settings to the **cluster checkout’s ignored `.env`**, alongside the existing data paths. Substitute the W&B account or team slug that owns the project. The run files default to a directory beside the model checkpoints on shared storage. Optionally set `WANDB_DIR` to another writable shared directory. Keep the API key in the login credential store.

   ```bash
   WANDB_MODE=online
   WANDB_ENTITY=your-account-or-team
   WANDB_PROJECT=eeg2video
   ```

3. Submit the regular job. On a compute node with W&B access, the LSF output prints the dashboard URL. The separate `HF_HUB_OFFLINE=1` setting keeps the model loader on the local checkpoint cache.

   ```bash
   mkdir -p outputs errors
   bsub < src/eeg2video/hpc/finetune_a.lsf
   # Replace JOBID with the submitted job number
   tail -f outputs/finetune_a_JOBID.out
   ```

   In the project workspace, overlay runs by `optimizer_step` and compare `val_top1`, `val_top5`, `val_loss` and `train_loss`. Group by job type and split; filter by seed and backbone learning rate. Tier A logs update loss, gradient norm and both learning rates every 10 updates, plus checkpoint boundaries. Validation metrics arrive at step 0, every 275 updates and the final step. Frozen-head evaluation logs follow its usual 55-update cadence. The run summary contains full-film and same-quarter endpoint metrics. Training accuracy uses the monitoring subset for Tier A and all training queries for the frozen-head job.

**Compute node without outbound access.** Set `WANDB_MODE=offline` in the cluster `.env` before submission. The job prints the exact `offline-run-...` directory. When the job finishes, use a network-enabled node with access to that directory, activate the venv, log in, and upload it:

```bash
WANDB_MODE=online wandb sync /actual/shared/path/wandb/offline-run-TIMESTAMP-ID
```

Online Tier A resumptions reuse a run ID stored in the experiment directory. Offline resumptions write a separate offline segment per allocation. Sync each printed directory and use the shared `experiment_id` and optimizer-step axis to compare segments. For managed W&B deployments use your organization's `WANDB_BASE_URL` for both login and training.

**Tier A runtime.** The 12-hour LSF request is a wall-time limit. There are 4,400 updates of 64 windows (281,600 training-window presentations), 17 monitoring passes including initialization, and a final selected-checkpoint scoring pass. Each second per optimizer update corresponds to about 1.22 hours across the training schedule. For example, 5 seconds/update gives 6.1 hours of updates, plus evaluation and final scoring. At update 55 the job prints the first measured ETA and writes `report/timing.json`. It refreshes every 55 updates, combining the latest block's seconds/update (including shared checkpoint writes) with the latest measured evaluation time. W&B shows `timing/remaining_training_hours` when enabled. The estimate excludes queue time, completed setup and final scoring. A resumed allocation updates the estimate from its own throughput.

### Embedding maps for a completed contrastive run

On the cluster, update the checkout and copy the LSF wrapper as for Tier A. From the repository root:

```bash
source /work3/s204684/Thesis/eeg2video/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs errors
export TIER_A_RUN=tier-a-30546371
bsub < src/eeg2video/hpc/embedding_maps.lsf
```

This CPU job reads the Tier A report and its matched Stage 3 reference. Keep both selected checkpoints
(`best-STEP.pt` and `step-STEP.pt`), the Stage 1/2 caches, and the cached REVE model on the cluster.
Copy back `$STAGE1_DIR/finetune/tier-a/seed-42/$TIER_A_RUN/embedding-maps-sample-42/`.
For Stage 3 alone, use `python -m eeg2video.embedding_maps --frozen frozen-heads-trainseed43-30514453`
in the project environment. Its output is next to that run's report. An explicit `--output PATH` selects a new directory.

Each movie moment contributes one uniformly sampled eligible validation viewer and one video vector.
Sample seed 42 fixes those pairs across all methods and checkpoints. The training seed comes from the run.
PCA, t-SNE and UMAP each produce two figures:

- **Native outputs.** Each encoder has its own fitted map. REVE has 512 dimensions and raw V-JEPA-2 has 1,408.
  Axes and distances are meaningful only within that panel. Tier A adds the tuned REVE representation before its head.
- **Shared outputs.** Each method fits one map over both modalities and all head states together, using the same axes
  for initialized heads, trained frozen-encoder heads and optionally Tier A. Video uses the stored training-moment
  mean and every head output has unit length as in retrieval. The two trained models both start from the matched
  initialization. Colors identify films, symbols distinguish modalities, and each line joins a matching EEG–video
  pair at the middle gallery moment of its film. The PCA movement figure follows those points from initialization
  to each selected model.

Use `alignment.csv` to check the pictures in the original dimensions. Per film, geometry Spearman correlation
compares the upper triangles of the EEG and video within-modality cosine matrices across matched moments.
For shared heads, `cosine_gain` is the matching-pair mean cosine minus the mean across all wrong moments in that film.
A positive increase supports greater moment specificity even when the two point clouds overlap. These descriptive
metrics use the plotted sample. The retrieval report scores all validation viewers. `coordinates.csv` preserves
recording and moment IDs for every plotted point. Nonlinear maps can distort distances.

### Viewer centering before contrastive training

Run `bsub < src/eeg2video/hpc/centering.lsf` from the repository root after copying the LSF file to the
cluster. It uses the same venv, dataset paths and optional W&B configuration as the frozen-head job.
It reads the seed-43 frozen reference `frozen-heads-trainseed43-30514453`, including its selected
`step-STEP.pt` and report. To repeat using seed 42, set `CENTERING_REFERENCE=frozen-heads-30513254` before
submitting. The equivalent CLI is `python -m eeg2video.centering --reference RUN --run NEW_NAME`.

Each training or validation EEG window is represented by its cached frozen REVE embedding minus the
mean of all eligible windows from the same viewer and role across their other available familiar films.
Every calibration window has equal weight. This models a new viewer with calibration EEG available
from other movies. A viewer needs at least one such movie. The split, training seed, batch size,
update count and evaluation cadence are inherited from the reference. Both conditions select their
own best checkpoint by validation full-film top-1. No additional encoder extraction is needed.

Copy back `$STAGE1_DIR/centering/seed-42/viewer-centered-JOBID/report/`. The primary comparison is
the full-gallery centered-minus-uncentered top-1 in `paired_differences.csv`, with a 95% validation-group
bootstrap interval on fixed films. `summary.csv` includes both gallery tests and top-5. `per_film.csv`
includes full-gallery matched-minus-other cosine using all validation queries and the top-1 gain when
each film is omitted (film 8 is *A Good Man*). `result.json` includes the proportion of same-viewer
neighbors among the five closest **other-film** EEG windows in the original 512-dimensional shared space
(one validation viewer-window per moment, sample seed 42). `calibration.csv` records the source films
and window counts for each target viewer–film. The report includes training curves and per-film gains.

### Inference-only centering of a fine-tuned encoder

Copy the LSF wrapper and submit `bsub < src/eeg2video/hpc/inference_centering.lsf` from the repo root.
The default is the seed-43 Tier A run `tier-a-30546371`. Use `TIER_A_RUN=NAME bsub < src/eeg2video/hpc/inference_centering.lsf`
for another completed run. The checkpoint and pinned offline REVE cache must be available on the cluster.

Copy back `$STAGE1_DIR/finetune/tier-a/seed-42/NAME/inference-centering/`. Validation EEG is encoded once
using the report-selected checkpoint. The original heads score each window twice, first as trained and then
after subtraction of its viewer's mean tuned embedding over eligible windows from other familiar films.
Read `result.json` for replay differences from the original rankings (zero changes indicates exact agreement).
Both arms of the paired comparison use the new inference pass. See `paired_differences.csv` for full-film
and same-quarter top-1 gains with group bootstrap intervals, `summary.csv` for top-5, and
`per_film.csv` and `centering_by_film.png` for consistency across films. This measures calibration
of a model trained on uncentered embeddings.
