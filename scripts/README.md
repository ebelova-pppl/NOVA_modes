# Scripts README

Use this document as the detailed script and scientific-method reference.
For a first run, start with [Getting started](../docs/getting_started.md) and
[Flux / Perlmutter environment setup](../docs/platforms.md).

**Current production rules require Python 3.10+, NumPy 2.x and SciPy.** The Perlmutter-like
Flux environment and matching RF/CNN packages are needed for AI-model use,
including historical RF-ranked presets, rather than for current rules sorting.
Matplotlib is additional for visual review. Existing detailed commands and
experiment notes are retained below.

Both rules sorting interfaces check for `numpy.trapezoid` before processing
inputs or writing outputs. A missing API reports the active NumPy version
and interpreter, with environment setup guidance. The canonical summary
also prints INVALID counts; `rejected_modes.csv` gives their diagnostics.
See the [E202806A02t045 runtime audit](../audits/recalculated_e202806a02t045_20260915/README.md)
for a corrected run that previously reported zero GOOD/BAD after splitting.

Unless stated otherwise, run examples from the repository root. For commands
using `$NOVA_REPO` or `$NOVA_DATA`, first source your platform's path helper
as described in the setup guide. On Flux, use the `tcsh` helper unless you
have explicitly started Bash.

## Find the workflow

| Task | Reference |
| --- | --- |
| Sort a new shot with current rules | [`sort_shot_mixed.py`](#sort_shot_mixedpy) |
| Make a compact CSV for sharing | [`compact_mode_csv.py`](#compact_mode_csvpy) |
| Export the common accepted-mode catalog | [`build_accepted_catalog.py`](#build_accepted_catalogpy) |
| Export surrogate equilibria, continua and mode scalars to HDF5 | [`export_nova_surrogate.py`](../docs/surrogate_hdf5.md) |
| Extract cases complete across n=1–10 from a surrogate HDF5 | [`extract_complete_surrogate_cases.py`](../docs/surrogate_hdf5.md#generate-and-read) |
| Version an HDF5 with user-confirmed zeros from NOVA's internal filter | [`confirm_nova_empty_scopes.py`](../docs/surrogate_hdf5.md#nova-filter-zero-records-v3) |
| Reconstruct continua with independent serial NOVA tasks under MPI | [`run_nova_continuum_mpi.py`](#run_nova_continuum_mpipy) |
| Back up and publish validated continuum reconstructions | [`publish_nova_continua.py`](#publish_nova_continuapy) |
| Audit or calibrate deterministic gates | [Rules reference](#deterministic-rule-sorting-production-and-calibration-interfaces) |
| Understand duplicate severity ranking | [Normalized severity](#normalized-gate-severity) and [deduplication](#final-good-production-deduplication) |
| View modes or apply manual corrections | [Viewer](#view_modes_csvpy), [labeler](#label_modes_fastpy), [adjudication](#manual-adjudication) |
| Check input validity or recalculated files | [Invalid inputs](#known-invalid-inputs-in-shot-sorting), [provenance audit](#training-shot-provenance-audit-audit_training_provenancepy) |
| Separate TAE-like and EAE-like modes | [Gap routing](#sorting-taes-vs-eaes-from-mixed-data-split_tae_eaepy) |
| Train or evaluate AI models | [CNN](#cnn-model-scripts), [RF](#random-forest-classifier), [LOSO](#run_loso_10py), [RF OOF](#rf_oof_checkpy) |
| Use older sorting interfaces | [RF sorter](#legacy-rf-shot-sorter), [single-model sorter](#sort_shotpy) |
| Recover earlier main-page instructions and metrics | [Archive guide](../docs/research_archive.md) |
| Transfer the complete project context | [Project state](../docs/project_state.md) |

## run_nova_continuum_mpi.py

Reconstruct native `datconN` files using each case's existing `gocont_tr`
executable. The scheduling follows the FRC atlas MPI driver: rank zero
coordinates independent serial calculations, one per `(shot, ntor)`, and
records failures without stopping unrelated tasks. This requires Python 3.10+
and, for MPI execution, `mpi4py` with a compatible MPI library.

**To match an existing eigenmode calculation, set `lmin,lmax` to NOVA's
internal harmonic range.** In the four verified legacy N1 cases, this means
two extra harmonics on each side of the saved mode range:
`lmin = m_min_saved - 2`, `lmax = m_max_saved + 2`, giving `nhar_saved + 4`
internal harmonics. For example, saved m=0..20 requires continuum m=-2..22.
The saved harmonic count alone does not identify the physical m limits;
verify the matching eigenmode run's `mmin,mtot` or `jmin_1,jmax_1` metadata.
Confirm the padding for other builds, including superNOVA. This matches the
existing basis; convergence requires a separate study. See the
[source trace and four-case table](../docs/surrogate_input_sources.md#saved-mode-harmonics-versus-internal-surface-field-harmonics-november-18).

Prepare a task CSV with required columns `shot,ntor,lmin,lmax`, for example:

```csv
shot,ntor,lmin,lmax
example_case,1,-3,108
example_case,2,-3,108
```

Use settings supported by the case executable and historical records. The
runner does not infer harmonic limits from `ntor` or perform convergence
studies. Before widening the range, verify that `lmax-lmin+1` fits the
executable's compiled array capacity; file/settings preflight and namelist
readback do not establish this. The November 19 N1 checks found capacities
of 64 harmonics for the frozen 135388 binary and 125 for the B12/W29/Y93
binaries. An oversized 135388 request returned zero but produced no `datcon`,
which the runner rejected. See the [convergence record](../docs/project_state.md#november-19-n1-harmonic-convergence-checks).

Optional CSV columns and defaults are `binary=gocont_tr` (relative
to the case directory), `gamma=1.66666666`, `iden=4`, `ksound=1`,
`ns_first=3`, `ns_last=201`, `ns_step=1`. Only the audited `iden=4`
workflow and unit radial-index increment are supported. Other radial grids
need matching executables and inputs; this driver does not compile them.

Each case must contain `mapdsk`, `mpout1`, `transp.dat`, and its executable.
The output root must be a new directory separate from the input tree. Check
all tasks without writing or launching NOVA:

```tcsh
python scripts/run_nova_continuum_mpi.py --dry-run \
  --tasks tasks.csv --data-root "$NOVA_DITW_ROOT" --output-root /path/to/new/run
```

On an allocated compute node, use `mpiexec -n 11 python` with the same
script and arguments, omitting `--dry-run`, for one coordinator and ten
workers. `--serial` runs the identical worker sequentially without MPI;
invoke `--serial` and `--dry-run` directly, without an MPI launcher.

The provided Slurm launcher accepts the same arguments. Submit from the
repository root with site-appropriate account, partition, and resources.
For Flux (`tcsh`), after preparing a Python environment containing `mpi4py`:

```tcsh
setenv NOVA_MPI_MODULE openmpi/4.1.6-gcc-13.2.0
setenv NOVA_MPI_PYTHON /path/to/mpi/environment/bin/python
sbatch --account=theory --partition=short --nodes=1 --ntasks=11 \
  --cpus-per-task=1 --mem=12G --time=00:10:00 \
  scripts/run_nova_continuum_mpi.sbatch \
  --tasks tasks.csv --data-root "$NOVA_DITW_ROOT" --output-root /path/to/new/run
```

`NOVA_MPI_MODULE` is optional when the matching MPI is already loaded.
The Slurm script uses Bash internally. Python may also be selected through
the active environment by leaving `NOVA_MPI_PYTHON` unset.

The output tree contains:

- `batch_manifest.json`: task settings, input/executable SHA-256 hashes, and
  worker-code hash; `results.csv` and `summary.json`: progress and final status.
- `cases/<shot>/N<n>/datcon<n>`, `outcon`, `commands`, `stdout.log`, and
  `receipt.json`: validated outputs and provenance for a successful task.
- `cases/<shot>/N<n>/attempts/0001/`, etc.: retained isolated input copies,
  executable, all native outputs, and attempt receipts, including failures.

Use `--resume` with the same task manifest, input files, worker code, and
output root. Completed tasks are skipped only after output hashes match;
failed tasks receive new attempt directories. Interrupted publication of a
validated calculation is completed without rerunning it. Changed inputs or
completed outputs cause explicit failures. The per-task timeout defaults to
1,200 seconds; BLAS/OpenMP threads are fixed at one per serial producer.

Validation checks process status, common Fortran error messages, emitted
namelist settings, unchanged copied inputs, and finite three-column native
output with valid radial bounds and at least one ordered boundary pair.
Native `datcon` values, including sentinels, remain unchanged. These checks
establish execution integrity; historical agreement and physical convergence
require separate comparisons using the shared continuum loader. A restored
file does not automatically change classifications or an HDF5 export.

## publish_nova_continua.py

Use after authorization to replace the live numbered continua with a validated
reconstruction. Publication is separate from calculation and HDF5 export.
The two phases are:

```tcsh
python scripts/publish_nova_continua.py prepare \
  --run-root /path/to/restored --data-root "$NOVA_DITW_ROOT" \
  --archive-root /path/to/new/publication
python scripts/publish_nova_continua.py apply \
  --archive-root /path/to/publication
```

`prepare` requires successful task receipts and a batch historical-validation
summary with no unavailable/failed sample comparisons. It rechecks the
reconstruction and equilibrium/TRANSP/executable hashes, snapshots live
file metadata and ACLs, and makes independent read-only project backups in
`before/<shot>/N<n>/datcon<n>`. The source tree is unchanged in this phase.

`apply` verifies the frozen plan, inputs, and backups, then creates a second
independent backup for every target under
`<shot>/N<n>/continuum_backups/<UTC-stamp>/datcon<n>`. Every adjacent backup
is checked before any numbered continuum is replaced. Files are staged in
their destination directory and replaced atomically. The existing unnumbered
`datcon` symlink is preserved. The installing user owns the replacement;
the previous owner's permissions are retained through an explicit ACL entry,
alongside the existing group and named-user permissions. This needs Linux
ACL tools (`getfacl`, `setfacl`) and write access to the destination directories.

Unexpected live content, changed metadata, redirected paths, changed source
inputs, or mismatched backups stop publication. Rerunning `apply` with the
same archive skips already-installed matching files and retains both backup
sets. Per-file events and `publication_summary.json` record progress; the live
root also receives `.continuum_restoration_<UTC-stamp>.json` with provenance.
The tool leaves mode files, selections, and HDF5 exports unchanged. Avoid
simultaneous producer writes to the target continua during publication.

## Current results and research records

The frozen production preset is v13. See [project state](../docs/project_state.md)
for installed-result counts, current input holds, review status, and model
provenance. [Retained review records](../audits/README.md) include reusable
manual corrections; affected shot reruns must explicitly pass their overrides.

Generated run exports, plots, detailed calibration artifacts, and one-off
experiment scripts are local archives. Historical examples below can name
those archived paths; follow the [archive guide](../docs/research_archive.md)
for recovery and use the current production commands for new shots.

## Shared input and command conventions

CSV input note: the shared mode-list readers accept either plain data rows or
an optional header row. Recognized path headers are `path`, `filepath`, and
`mode_path`; recognized label headers are `label`, `validity`, `class`, `target`,
`manual_label`, and `rf_label`. Blank lines and `#` comment lines are ignored.

Direct `scripts/*.py` entry points use the shared `_repo_bootstrap.py` helper
to prepend the current checkout's `src/` directory before project imports.
They therefore work from outside the repository and with `PYTHONPATH` unset.
Platform path configs are still recommended for `NOVA_DATA`,
`NOVA_DITW_ROOT`, model paths, runtime defaults, and interactive Python use.
The CNN trainers use `$NOVA_TRAIN_CSV` when set and otherwise fall back to the
canonical `training_labels/tae_like_train.csv` in the same checkout.

## Known invalid inputs in shot sorting

`make_tae_like_list.py`, `sort_shot_rules.py`, and both methods of
`sort_shot_mixed.py` use the shared `src/input_validity.py` registry reader.
`configs/known_invalid_inputs.csv` excludes N1 in `nstx_135388`,
`nstxuG121123B12`, `nstxuG142301W29` and `nstxuG142301Y93` for
continuum/eigenmode mismatch, and the whole `nstxuG133964R06` shot after
the user's visual assessment of poor eigenmode structures and some spectra
peaking at the largest retained poloidal harmonic (cause unconfirmed).
The recalculated C50/N1 inputs were accepted by the user on 2026-09-11 and
their exclusion removed; subsequent runs route and classify them normally.
See the [C50 correction review](../audits/c50_n1_recalculated_20260911/README.md).
It matches the exact shot basename; `ntor` is a positive integer for one n,
or `*` for every n in a whole shot, including files added later. Whole-shot
entries take precedence if a per-n entry also exists. Relocating the data
does not lose the exclusion. This applies before
TAE/EAE routing, including modes formerly routed to EAE. Missing or malformed
registry data aborts the run rather than silently dropping the exclusion.

Rules exports use `processing_status=INVALID, final_decision=INVALID`;
RF-CNN exports use `status=rejected, final_label=invalid`. Both retain the
reason `KNOWN_INVALID_INPUT` and an explanation with issue, reviewer, date,
evidence, and registry SHA-256. `rejected_modes.csv` contains the excluded
rows, which cannot enter TAE/EAE, GOOD/BAD, or final representative lists.
`n_known_invalid_inputs` is recorded in shot and per-n summaries and printed
by the canonical sorter. Manual morphology overrides cannot revive INVALID
inputs. Registry entries persist until corrected inputs are reviewed and
the corresponding entry removed. Raw loaders/viewers remain available for
diagnosis. No new classifier feature or morphology gate is introduced.

The standard commands apply the registry automatically, for example:

```text
python scripts/sort_shot_mixed.py --method rules --shot_dir /path/to/SHOT --out_dir /path/to/output
```

## CNN model scripts

- `cnn_hybrid.py`
- `cnn_straightened.py`
- `cnn_raw.py`
- `cnn_classify.py`
- `cnn_raw_classify.py`

### Training

These are AI-development instructions. Use the [platform setup guide](../docs/platforms.md)
for the appropriate Flux CPU or Perlmutter GPU environment. Routine rules
sorting does not require running a trainer. Unless a command gives an absolute
script path, run it from the repository root.

All CNN training scripts default to the labeled list from `$NOVA_TRAIN_CSV`.
For portability, paths in training CSVs should be stored relative to
`$NOVA_DATA`, for example `nstx_120113/N5/egn05w.1234E+02`.

The current canonical/default good/bad training list is
`training_labels/tae_like_train.csv`. It contains 2,327 rows from 14 shots,
with 575 GOOD and 1,752 BAD labels. The user-confirmed N1 exclusions in
135388/W29/Y93/B12 account for 63 archived BAD rows in
`audits/n1_training_alignment_20260910/suspended_training_n1.csv`.
Existing RF/CNN checkpoints retain their earlier training provenance.
Q62 is suspended pending correction of its
suspect upper continuum boundary; its 249 reviewed rows remain preserved in
the complete 15-shot `training_labels/tae_like_v3.csv` snapshot. Older
four-shot TAE-only and mixed TAE/EAE lists are archived under
`training_labels/old_4shots_tae_only_labels/` and
`training_labels/old_4shots_mixed_labels/`.

```bash
module load pytorch

python scripts/cnn_raw.py \
  --train_csv training_labels/tae_like_train.csv \
  --data_dir /path/to/nova/data \
  --refit_full_before_save \
  --model_out models/nova_cnn_raw.pt

python scripts/cnn_straightened.py \
  --train_csv training_labels/tae_like_train.csv \
  --data_dir /path/to/nova/data \
  --refit_full_before_save \
  --model_out models/nova_cnn_straightened.pt

python scripts/cnn_hybrid.py \
  --train_csv training_labels/tae_like_train.csv \
  --data_dir /path/to/nova/data \
  --refit_full_before_save \
  --model_out models/nova_cnn_hybrid.pt
```

`cnn_raw.py`, `cnn_straightened.py`, and `cnn_hybrid.py` have command-line
interfaces; run each script with `-h` for all training, data-path, and
preprocessing options. The raw CNN resamples the radial grid to `--R_target`
before padding/cropping the raw harmonic axis to `--M_target`.
When `--data_dir` is provided, relative mode paths in the training CSV are
resolved relative to that directory instead of requiring `$NOVA_DATA`.
For continuum-aware experiments, `cnn_raw.py` accepts `--continuum_branch`.
The raw signed mode remains a one-channel `(m,r)` image. A separate 1D branch
receives four radius-aligned arrays: peak-normalized
`W(r)=sum_m|xi_m(r)|^2`, `du=(sqrt(high2)-omega)/omega`,
`dl=(omega-sqrt(low2))/omega`, and a continuum-validity mask. The mode trunk
is collapsed only over the harmonic axis, then concatenated with the 1D
continuum features at the corresponding radial bins before radial pooling.
`du` and `dl` are clipped to `--continuum_clip` (default `5.0`). Missing
continuum gives zero `du`, `dl`, and mask values while preserving `W(r)`.
Checkpoints save `model_type=cnn_raw_continuum_branch`; use
`--cnn_model_kind cnn_raw_continuum_branch` or `auto` for inference. The
retired broadcast-channel checkpoints remain loadable as
`cnn_raw_continuum`, but `cnn_raw.py` no longer trains that architecture.
For an architecture-only ablation, pass `--continuum_branch` together with
`--continuum_branch_zero_inputs`. This keeps the same 1D branch, radial fusion,
and classifier head but supplies an exact zero tensor for all four branch
inputs during both training and checkpoint inference. In LOSO, the matching
driver option is `--cnn_continuum_branch_zero_inputs`.
`cnn_raw.py` uses one shared OneCycleLR plus gradient-clipping recipe for both
split training and the optional production full-data refit. The raw CNN
default `--lr=0.02` is the OneCycle peak LR, chosen from a small sweep because
it reduced false negatives for GOOD modes compared with `0.01`; this is
preferred for NOVA-C follow-up, where keeping a possibly unstable mode is more
important than minimizing false positives.

For imbalanced or collapse-prone LOSO subsets, `cnn_raw.py` also accepts
`--pos_weight`. This is the PyTorch binary-loss weight for the positive class,
where positive means `good`. Use `--pos_weight auto` to compute
`n_bad/n_good` from the current training labels, or pass a positive number to
force a value. The default is unweighted loss.

By default, the CNN trainers use a stratified train split, evaluate on the
held-out split, and save the best held-out checkpoint. For production sorting
or apples-to-apples checks against the RF model, pass
`--refit_full_before_save`: `cnn_raw.py` first reports metrics from the best
held-out checkpoint, then trains a fresh production model on the full labeled
CSV for the configured `--epochs` using the same recipe. The default cycle
starts at `--lr / 20`, reaches `--lr` during the first 10% of batch steps, and
cosine-anneals to one hundredth of the initial LR. Gradient norm is clipped to
`1.0`. Configure these with `--onecycle_div_factor`,
`--onecycle_final_div_factor`, `--onecycle_pct_start`, and
`--grad_clip_norm`; use `--grad_clip_norm none` (also `off` or `0`) only for
controlled ablations. Checkpoints record the recipe, split metrics, and saved
training scope.

To expose quiet prediction collapse without cluttering normal logs,
`cnn_raw.py` checks prediction health at the normal epoch-reporting cadence but
prints only warnings. Starting at epoch 5, it warns when GOOD labels exist but
zero GOOD modes are predicted, when predictions are near-all-BAD or
near-all-GOOD, or when `p_good` is nearly constant. The warning includes the
predicted/true GOOD counts, GOOD fractions, and `p_good` mean/range. The
full-data refit is checked with a deterministic evaluation loader, and its
final prediction-health values are stored in the checkpoint under
`final_prediction_health`.

All three CNN training scripts seed Python, NumPy, and PyTorch from their seed
configuration so training runs are reproducible by default.

The CNN trainers print the selected Torch device, visible CUDA devices, and
free/total GPU memory before training. All three CNN trainers accept
`--device` and honor `NOVA_TORCH_DEVICE`, for example:

```bash
export NOVA_TORCH_DEVICE=cuda
python "$NOVA_REPO/scripts/cnn_raw.py" --batch_size 32
```

Inside a Perlmutter interactive allocation, launch the Python process with
`srun` so it runs on the allocated GPU node rather than on the login shell:

```bash
salloc --nodes 1 --qos interactive --time 1:00:00 --constraint gpu --gpus 1 --account m314_g
srun --nodes 1 --ntasks 1 --cpus-per-task 1 --gpus-per-task 1 python -u "$NOVA_REPO/scripts/cnn_raw.py" --batch_size 32
```

If CUDA reports out-of-memory for these small CNNs, first check the printed
free/total memory and try `--batch_size 8` or `--batch_size 4`. To diagnose
environment issues without using GPU memory, run raw CNN with `--device cpu` or
set `NOVA_TORCH_DEVICE=cpu` for the older trainers.

After sourcing `configs/paths/nova_paths.nersc.sh`, `nova_gpu_smoke` runs a
small Torch CUDA allocation through `srun` and prints timing for device report,
first tensor allocation, matmul, and CPU copy. `nova_run_cnn_raw --batch_size 32`
runs the raw CNN through the same Slurm launch path. The helpers default to
`NOVA_CPUS_PER_TASK=1`; if you set a larger value, request matching CPUs in the
`salloc` command.

For **AI training and inference** on PPPL Flux with the default `tcsh` shell, source
`configs/paths/nova_paths.flux.csh`. It resolves `NOVA_REPO` from the current
Git checkout; sets `NOVA_MODELS`, the rebuilt training root `$NOVA_DATA`, the
live shot root `$NOVA_DITW_ROOT`, `NOVA_TRAIN_CSV`, and
`NOVA_TRAIN_CSV_TAE`; defaults `NOVA_TORCH_DEVICE=cpu`; and provides CPU
helpers. The Bash companion `configs/paths/nova_paths.flux.sh` currently sets
`$NOVA_DITW_ROOT` but not `$NOVA_DATA`, so Bash users must set a training root
themselves for workflows that resolve relative CSV paths.

```tcsh
module load anaconda3
source `conda info --base`/etc/profile.d/conda.csh
setenv CONDA_PKGS_DIRS /p/hym/conda_pkgs
conda activate /p/hym/conda_envs/nova-perlmutter
cd /path/to/your/NOVA_modes
source configs/paths/nova_paths.flux.csh
nova_cpu_smoke
nova_run_cnn_raw --batch_size 32 --cache_data
```

The shared Flux **AI** environment uses scikit-learn `1.9.0` to match the
Perlmutter-trained RF checkpoint. This matching environment is optional for
current rules sorting, as explained in the [platform guide](../docs/platforms.md).
That scikit-learn release requires `narwhals>=2.0.1`.
Install scikit-learn without `--no-deps`, or repair an earlier no-dependency
upgrade in the activated environment with:

```tcsh
python -m pip install "narwhals>=2.0.1"
python -m pip check
python -c "import sys, sklearn, narwhals; print(sys.executable); print('sklearn', sklearn.__version__); print('narwhals', narwhals.__version__)"
```

On Perlmutter, after a GPU allocation, experimental continuum-branch LOSO
can use the same driver. These examples use the current 14-shot list. For a
Flux CPU experiment, use a writable `--work_root` and add
`--cnn_launch plain --cnn_device cpu --sort_device cpu`.

```bash
python "$NOVA_REPO/scripts/run_loso_10.py" \
  --train_csv "$NOVA_TRAIN_CSV" \
  --data_dir "$NOVA_DATA" \
  --out_root "$NOVA_REPO/outputs/loso_14_raw_continuum_branch_M100_bs8" \
  --work_root "$SCRATCH/nova_s/loso_14_raw_continuum_branch_M100_bs8" \
  --cnn_batch_size 8 \
  --cnn_m_target 100 \
  --cnn_continuum_branch
```

To isolate the effect of the new architecture from the physical branch
features, use a separate output directory and add the zero-input control:

```bash
python "$NOVA_REPO/scripts/run_loso_10.py" \
  --train_csv "$NOVA_TRAIN_CSV" \
  --data_dir "$NOVA_DATA" \
  --out_root "$NOVA_REPO/outputs/loso_14_raw_continuum_branch_zero_M100_bs8" \
  --work_root "$SCRATCH/nova_s/loso_14_raw_continuum_branch_zero_M100_bs8" \
  --cnn_batch_size 8 \
  --cnn_m_target 100 \
  --cnn_continuum_branch \
  --cnn_continuum_branch_zero_inputs \
  --cnn_cache_data \
  --cnn_refit_full_before_save
```

Bash users should source `$(conda info --base)/etc/profile.d/conda.sh` before
`conda activate`, then source `configs/paths/nova_paths.flux.sh` instead.

Flux portability check: with matching package versions in the `/p/hym` conda
environment, RF inference and all three Perlmutter-trained CNN checkpoints
(`cnn_raw`, `cnn_straightened`, `cnn_hybrid`) produced identical outputs on
Flux and Perlmutter for the checked modes.

The Flux configs also redirect cache and user-level Python paths into `/p/hym`
(`XDG_*`, `PIP_CACHE_DIR`, `MPLCONFIGDIR`, and `PYTHONUSERBASE`) so package
installs and generated cache files do not refill the small home directory.

For older Perlmutter-trained CNN checkpoints that do not contain
`model_type`/preprocessing metadata, `cnn_classify.py` can infer raw,
straightened, or hybrid from filenames containing `raw`, `straightened`, or
`hybrid`. If the filename is generic, pass the kind explicitly:

```bash
python "$NOVA_REPO/scripts/cnn_classify.py" \
  --model /path/to/checkpoint.pt \
  --model_kind cnn_raw \
  --path /path/to/mode
```

If raw CNN training is slow because the shared filesystem is lagging, use
`--cache_data` to preprocess the train/test tensors once and keep them in RAM:

```bash
nova_run_cnn_raw --batch_size 32 --cache_data
```

August 28, 2026 raw-CNN refresh from the then-current 14-shot
`training_labels/tae_like_train.csv` snapshot (2,390 rows; batch size 8,
`M_target=100`, seed 42, unweighted loss):

- best 20% stratified-split checkpoint at epoch 40: accuracy=`0.9539`,
  CM=`[[353, 9], [13, 102]]`, GOOD precision/recall/F1=
  `0.919 / 0.887 / 0.903`
- active checkpoint: fresh 80-epoch full-CSV refit on all 2,390 rows, with
  `M_target=100`, `R_target=201`, robust normalization, and no detected
  prediction collapse
- log: `outputs/cnn_raw.txt`

Previous pre-B12 13-shot TAE-like raw-CNN retraining checks:

- `cnn_raw.py`, `M_target=100`, batch size 32: accuracy=`0.971`,
  CM=`[[394, 6], [9, 112]]`, GOOD precision/recall/F1=`0.949 / 0.926 / 0.937`
- previous `M_target=54` check: accuracy=`0.954`, CM=`[[394, 6], [18, 103]]`,
  GOOD precision/recall/F1=`0.945 / 0.851 / 0.896`

Previous expanded 10-shot TAE-like raw-CNN retraining check:

- `cnn_raw.py`: accuracy=`0.9693`, CM=`[[290, 5], [8, 121]]`, GOOD
  precision/recall/F1=`0.9603 / 0.9380 / 0.9490`
- previous production refit: all 2,125 labels, 80 OneCycleLR epochs, final loss
  `0.0008`

Targeted LOSO check for held-out `nstxuE205052A01t022` with OneCycleLR and
gradient clipping in both split training and full-data refit:

- nine-shot training list: `outputs/loso_10/folds/nstxuE205052A01t022/train.csv`
- internal split best accuracy: `0.9617`, CM `[[245, 6], [8, 107]]`
- production full-refit CNN CM on the held-out shot:
  `[[191, 28], [1, 73]]`
- held-out-shot accuracy: `0.9010`
- GOOD precision/recall/F1: `0.7228 / 0.9865 / 0.8343`
- output: `outputs/loso_onecycle_both_nstxuE205052A01t022/`

Earlier controlled ablations on this fold established that clipping prevents
the full-refit collapse, while OneCycle improves precision compared with
constant LR. The symmetric recipe strongly favors GOOD recall on this shot
but produces more false positives than the earlier asymmetric experiment.
The complete LOSO result is recorded below.

Completed symmetric-recipe 10-shot LOSO result:

- output: `outputs/loso_10_onecycle_both/`
- CNN CM: `[[1402, 74], [67, 582]]`
- CNN accuracy: `0.9336`
- CNN GOOD precision/recall/F1: `0.8872 / 0.8968 / 0.8920`
- combined-policy CM: `[[1418, 58], [86, 563]]`
- combined-policy accuracy: `0.9322`
- combined-policy GOOD precision/recall/F1:
  `0.9066 / 0.8675 / 0.8866`

Compared with the previous raw-CNN LOSO run, false negatives decreased from
140 to 67 while false positives increased only from 71 to 74. All 10
full-data refits completed 80 epochs without collapse. CNN was the strongest
aggregate LOSO model by accuracy, GOOD recall, and GOOD F1. The NSTX-U G-case
folds remain the weak group: aggregate CNN GOOD recall is `0.425` there,
compared with `0.933` for the original NSTX shots and `0.942` for NSTX-U
E-case shots.

Previous four-shot TAE-like retraining checks used threshold 0.5 for CNN
evaluation. Those checkpoints are archived under `models/old_4shots_models/`:

- `cnn_raw.py`: best accuracy=0.96, CM=[[126 5][4 81]]
- `cnn_straightened.py`: best accuracy=0.95, CM=[[126 5][6 79]]
- `cnn_hybrid.py`: best accuracy=0.96, CM=[[129 2][6 79]]

### Classification

The active CNN checkpoint is `models/nova_cnn_raw.pt`. The straightened and
hybrid commands below require a separately trained or explicitly chosen
historical checkpoint; those filenames are not active top-level model files.
Historical four-shot checkpoints are under `models/old_4shots_models/`.

```bash
python scripts/cnn_classify.py --model models/nova_cnn_raw.pt --path /mode_file_path/
python scripts/cnn_classify.py --model /path/to/nova_cnn_straightened.pt --path /mode_file_path/
python scripts/cnn_classify.py --model /path/to/nova_cnn_hybrid.pt --path /mode_file_path/
python scripts/cnn_classify.py --model models/nova_cnn_raw.pt --csv training_labels/tae_like_train.csv --out preds.csv
```
or using env and running from $SCRATCH or other dir
```bash
python $NOVA_REPO/scripts/cnn_classify.py --model $NOVA_REPO/models/nova_cnn_raw.pt --path $NOVA_DATA/nstx_120113/N5/egn05w.6606E+02
```

`cnn_classify.py` is the shared inference entry point for raw, straightened, and
hybrid CNN checkpoints. Older straightened/hybrid checkpoints that do not save
preprocessing metadata fall back to the legacy defaults and emit a warning so
the behavior is explicit. Older raw checkpoints can be loaded with
`--model_kind cnn_raw` when auto-detection is ambiguous.

To handle the large variation in the number of poloidal harmonics in NOVA outputs, the CNN input was transformed to a straightened ridge representation. The dominant harmonic `m_c(r)` was estimated from a weighted mean of amplitude, and a small window `m_c(r) +/- M` was extracted, with `M ~ 8-12`.

Modified to **HybridCNN** = 2D mode `(m, r)` + 8 scalars.

---

## Random Forest classifier

- `rf_train_classify.py` — new name for RF script
- `legacy/nova_mode_classifier.py` — old name

### Training

To train the mode classifier, use the relevant labeled list. For example, to
train on the TAE-like side of the mixed data, first set `$NOVA_DATA` to the
training-data root using the platform helper or an explicit environment
setting. This RF script resolves relative CSV paths through `$NOVA_DATA`;
it has no `--data_dir` option.

```bash
python scripts/rf_train_classify.py --train_csv training_labels/tae_like_train.csv \
       --model_out models/nova_mode_classifier.joblib
```
Or, using env variables and running from $SCRATCH:
```bash
python $NOVA_REPO/scripts/rf_train_classify.py --train_csv $NOVA_TRAIN_CSV \
       --model_out nova_mode_classifier.joblib
```

`nova_mode_classifier.joblib` is a binary file that stores the trained ML model, i.e. a saved scikit-learn model (`StandardScaler + RandomForest`).

To retrain RF on the current canonical TAE-like list:

```bash
python "$NOVA_REPO/scripts/rf_train_classify.py" \
  --train_csv "$NOVA_REPO/training_labels/tae_like_train.csv" \
  --model_out "$NOVA_REPO/models/nova_mode_classifier.joblib"
```

The current script runs five-fold cross-validation on the complete input and
reports a 90/10 stratified evaluation. It then explicitly refits the pipeline
on all input rows before saving the deployment checkpoint.

August 28, 2026 RF refresh from the then-current 14-shot
`training_labels/tae_like_train.csv` snapshot:

- input: 2,390 rows (576 GOOD and 1,814 BAD); mean five-fold row-wise CV
  accuracy=`0.9448`
- 239-row stratified holdout: CM=`[[169, 12], [4, 54]]`, accuracy=`0.933`,
  GOOD precision/recall/F1=`0.818 / 0.931 / 0.871`
- saved checkpoint fit: all 2,390 rows (576 GOOD and 1,814 BAD), using the
  production 22-feature `rf_w_star_max_22_v2` schema
- log: `outputs/rf_out.txt`

Most recent RF OOF check, run on the 13-shot list before merging B12:

- CM=`[[1967, 37], [91, 515]]`
- accuracy=`0.951`
- GOOD precision/recall/F1=`0.933 / 0.850 / 0.889`
- output: `outputs/rf_oof_13shots/`

The active RF checkpoint is `models/nova_mode_classifier.joblib`, refreshed
from the August 28 Q62-free snapshot as described above. The current list has
2,327 rows; the checkpoint has not been retrained on it. Previous four-shot
RF checkpoints are archived under
`models/old_4shots_models/`.

The component six-shot list is `training_labels/additions/tae_like_6new.csv`, with
relative `$NOVA_DATA` paths and the same full schema as `tae_like_train.csv`.
For interactive review, `label_modes_fast.py` can use it with `--mode-list`:

```bash
python "$NOVA_REPO/scripts/label_modes_fast.py" \
  "$NOVA_DATA/nstxuE202855A01t020/N1" \
  --mode-list "$NOVA_REPO/training_labels/additions/tae_like_6new.csv" \
  --rf-model "$NOVA_REPO/models/nova_mode_classifier.joblib"
```

### Classification

To classify a mode, replace `/path/to/mode` with the file path:

```bash
python scripts/rf_train_classify.py --model_in models/nova_mode_classifier.joblib --classify /path/to/mode
```

<a id="continuum-aware-features-optional"></a>

### Continuum-aware features and optional experiments

The current 22-feature RF schema includes continuum-related features from the
NOVA `datcon` file in addition to structural / roughness features. The
crossing and extremum extensions described below are optional experiments.

#### Expected `datcon` location and naming

For a mode file located in a directory like:

```text
.../<shot>/N5/egn05w.XXXXE+YY
```

the code looks for a continuum file in the **same** directory, with the name:

- `datcon<n>` where `<n>` is the toroidal mode number inferred from the path, e.g. `datcon5`

#### What happens if `datcon` is missing?

For standalone RF feature extraction, if the continuum file is not found
or cannot be parsed, the code will:

1. Print a warning **once per directory** about unavailable continuum data.
2. Preserve the feature schema and fill the continuum columns with fallback
   values: `r_star=0`, `delta2_eff=1e30`, `S=1e30`, `W_star=0`, and
   `W_star_max=0`.

This retains the same 22 columns; it does not select a separately trained
structural-only model. Predictions can differ from runs with valid continuum
data. Both methods of the canonical shot sorter instead abort when a required
`datcon<N>` file is missing, as described in [input validity](#known-invalid-inputs-in-shot-sorting).

Legacy `datcon<N>` files sometimes use a tail sentinel value near `1000.000`
instead of `NaN`. The shared datcon loader now treats values `> 999` as missing
so those edge points do not contaminate continuum features or TAE/EAE splitting.

The shared cleanup is `datcon-monotonic-tail-v1` (adopted 2026-09-08).
Before the older spike repair, it finds the final contiguous run where both
finite, ordered boundaries increase strictly. Require at least two rising
steps. For each boundary, its maximum `df/dr` must exceed both 100 and five
times the median absolute slope in the four-sample interval preceding the
whole run. Then backtrack to the first step where either slope exceeds 100;
the onset must be within 0.08 of the last jointly defined point. Hold each
finite boundary from there onward at its own preceding frequency. This
preserves continuity and does not extrapolate missing continuum. Existing
paired-spike repair and single-boundary trimming remain fallbacks.

The radial coordinate uses the datcon header and native `nr`; this repair
runs at every resolution, with calibration verified on nr=201. The last
defined continuum point may be well inside r=1. For E204645A16t015 N10 the
first replaced sample is r=0.875, held at the r=0.870 value. The upper
boundary's earlier rise is partly retained. Source datcon files are never
edited. Plotting, splitting, rule diagnostics, RF feature extraction, and
continuum-aware CNN training/inference all use this same implementation.
Raw CNN mode-only images are unaffected. Dataset caches are created in
memory per process, so new runs reload the repaired continuum. Saved RF
feature bundles remain historical data; recompute them for a new experiment.

Rules and RF-CNN shot/per-n summaries record
`continuum_preprocessing_version`; newly trained RF models and CNN
preprocessing metadata also record the version when relevant. The active
2026-08-28 checkpoints are unchanged and predate this repair. Feature column
names/order are unchanged, while continuum-derived values may differ.
To reproduce pre-adoption outputs, use their historical source checkout
(`64fc889` is the last old-loader commit), in addition to the named rule
configuration. The configuration freezes rejection/routing settings rather
than the separately versioned shared preprocessing.

#### Continuum-derived features used

The feature vector includes these continuum scalars, with the fallbacks above
when continuum data are unavailable:

- `delta2_eff`: mode-weighted squared distance outside the local interval
  between the stored lower and upper TAE-gap boundaries; it is zero inside
  that interval
- `r_star`: first radial grid point attaining the minimum of that gap-distance
  quantity; it is not necessarily a continuum crossing
- `S`: absolute separation between the mode centroid and `r_star`, normalized
  by the mode radial width
- `W_star`: fraction of total radial mode energy within one mode width of
  `r_star`
- `W_star_max`: largest peak-normalized radial mode energy at any interpolated
  lower/upper continuum-boundary root

The current production RF schema has 22 features. It removes the raw `omega`
feature used by the previous checkpoint and adds `W_star_max`. Missing or
invalid continuum data use the existing safe fallback, with
`W_star_max = 0`.

#### Experimental energy-aligned `r_star` tie break

`--r-star-energy-tie` preserves the minimum gap-distance condition but, when
several radial points share that minimum, selects the point with maximum
`W(r)`. Equal-energy ties use the larger radius. This changes `r_star`, `S`,
and `W_star` without changing the 22 feature names, so checkpoints and bundles
store a distinct `_rstar_energy_tie_v1` schema suffix and classification must
use the same option. The active checkpoint retains the legacy first-minimum
rule.

Example shuffled-fold check:

```bash
python scripts/rf_oof_check.py training_labels/tae_like_v2_nonG.csv \
  --model_in models/nova_mode_classifier.joblib \
  --r-star-energy-tie \
  --out_oof rf_rstar_energy_oof.csv \
  --out_suspects rf_rstar_energy_suspects.csv
```

On the corrected 2610-row list, this rule worsened shuffled five-fold FN from
`92` to `97` and true shot-wise LOSO FN from `130` to `142`; G-shot LOSO FN
changed `31 -> 37`. Combining it with the three extrema features gave LOSO FN
`134` overall and `36` for G shots, still worse than baseline. Keep this option
for reproducibility only; do not use it with the active checkpoint or promote
it without new evidence.

#### Experimental boundary-crossing RF features

The default RF schema used by `models/nova_mode_classifier.joblib` already
includes `W_star_max`. For experiments only,
`rf_train_classify.py --crossing-features` appends the other six crossing
features, producing a 28-feature schema:

- `n_cross`
- `r_star_max`, `W_star_sum`
- `r_star_high_shear`, `W_star_high_shear`, `W_star_high_shear_sum`

The shear-weighted quantities use
`max(r_cross - r_shear0, 0)^2`, with `--r_shear0 0.2` by default. Experimental
models remain ordinary sklearn pipeline `.joblib` files, but include feature
schema metadata. They are not yet supported by `sort_shot.py`,
`sort_shot_mixed.py`, or the interactive labeling workflow.

Example training command:

```bash
python "$NOVA_REPO/scripts/rf_train_classify.py" \
  --train_csv "$NOVA_TRAIN_CSV" \
  --crossing-features \
  --model_out "$NOVA_REPO/models/nova_mode_classifier_crossing.joblib"
```

The bundle defaults to
`models/nova_mode_classifier_crossing_bundle.joblib`. The trainer refuses to
overwrite the active legacy checkpoint with an experimental model.

Run an apples-to-apples OOF experiment with the same feature option:

```bash
python "$NOVA_REPO/scripts/rf_oof_check.py" \
  "$NOVA_TRAIN_CSV" \
  --model_in "$NOVA_REPO/models/nova_mode_classifier.joblib" \
  --crossing-features \
  --out_oof rf_crossing_oof.csv \
  --out_suspects rf_crossing_suspects.csv
```

Here `--model_in` supplies the RF pipeline/hyperparameters as the OOF template;
the folds are fitted on the selected 28-feature schema. To classify one mode
with an experimental checkpoint, pass `--crossing-features` together with
`--model_in` and `--classify`.

The full crossing schema and simpler outer-radius/high-shear variants did not
improve OOF performance. They were strongly correlated with `W_star_max`. The
promoted production configuration is the previous feature set minus `omega`,
plus `W_star_max`.

#### Experimental inner-extremum RF features

`--extremum-features` appends three mode-to-continuum-alignment scalars to the
production vector, producing the opt-in 25-feature
`rf_extremum_energy_25_v2` schema:

- `ext_dr`: distance between `r_peak = argmax W(r)` and the jointly matched
  inner upper-boundary minimum or lower-boundary maximum;
- `ext_df_gap`: signed relative frequency clearance, positive on the local gap
  side for either boundary type;
- `ext_energy_frac`: fraction of integrated `W(r)` within
  `|r-r_e| <= 0.03` of the matched extremum.

The search uses physical-frequency boundaries over `0.03 <= r <= 0.40` and
the fixed audit scales `dr=0.02` and `abs(df)=0.03` to select one joint match.
The scales choose the candidate; they do not classify it. The local-energy
fraction uses a fixed radial half-width of `0.03`. Missing continuum or no
detected inner extremum uses the deterministic fallback `(1, 1, 0)`.

Example same-fold ablation:

```bash
python scripts/rf_oof_check.py training_labels/tae_like_v2_nonG.csv \
  --model_in models/nova_mode_classifier.joblib \
  --extremum-features \
  --out_oof rf_extremum_oof.csv \
  --out_suspects rf_extremum_suspects.csv
```

Experimental training uses the same option and defaults to
`nova_mode_classifier_extremum.joblib`; classification with that checkpoint
must also pass `--extremum-features`. The option can be combined with
`--crossing-features`, producing a 31-feature schema. Experimental schemas are
not supported by the shot sorters or interactive labeling workflow.

On the corrected 2610-row list, shuffled five-fold FN changed `92 -> 89`.
True 13-fold shot-held-out FN remained `130`, while FP improved `42 -> 40`;
G-shot FN changed `31 -> 32`. The active 22-feature checkpoint was therefore
not replaced. See `docs/project_state.md` for the full matrices and the earlier
prominence-feature comparison.

Synthetic crossing, extremum, and schema checks use `unittest`:

```bash
PYTHONPATH="$NOVA_REPO/src" python -m unittest discover \
  -s "$NOVA_REPO/tests" -v
```

---

## Sorting TAEs vs EAEs from mixed data: `split_tae_eae.py`

Split a shot directory or CSV list of modes into TAE-like vs EAE-like groups
using the upper TAE gap boundary from the local `datcon<N>` file.

This standalone splitter is a family-routing utility. It does not apply the
known-invalid-input registry or the full production input checks. Use
`make_tae_like_list.py` for validated preprocessing, or `sort_shot_mixed.py`
for final production selections.

It reuses the standard NOVA mode loader plus the existing continuum-file lookup
logic. For each mode it computes:

- `dist = sqrt(upper2) - omega`
- `signed_delta`: weighted mean of `dist`, normalized by the weighted RMS of `dist`
- `fraction_below_upper2`: weighted fraction of mode energy where `dist > 0`

Default rule:

- `fraction_below_upper2 < 0.2` → `above_upper2` (EAE-like), regardless of `signed_delta`
- `fraction_below_upper2 > 0.5` → `below_upper2` (TAE-like)
- `fraction_below_upper2 < 0.4` and `signed_delta < -0.1` → `above_upper2` (EAE-like)
- otherwise → `mixed`

By default, `mixed` rows are written into the TAE-like output CSV so marginal
modes stay on the TAE side, but the full CSV still records `gap_region=mixed`
for inspection.

The comparison at 0.2 is strict; equality uses the remaining branches.
`--fraction_direct_eae_threshold` sets this cutoff (default 0.2; zero restores
the previous split). All split/preprocessing and rules/RF-CNN sorter paths
use the same decision in `src/tae_eae_features.py`. Fractions and distances
are still computed from the existing shared continuum data.

### Usage

For a new shot directory, the simplest workflow is:

```bash
python scripts/split_tae_eae.py \
  --shot_dir /path/to/nstx_135388 \
  --out_dir split_outputs/nstx_135388
```

This scans `N1` through `N10` for `egn*` files and writes:

- `all_modes.csv` — generated list of all scanned mode files
- `tae_like.csv` — strict TAE-like plus mixed modes
- `eae_like.csv` — EAE-like modes
- `all_modes_tae_eae_split.csv` — full audit table with split scalars and errors

For shot-directory input, the generated path column uses absolute paths so the
split outputs can be used directly by downstream scripts.

Use `--n_min`, `--n_max`, or `--pattern` for shots with a different directory
range or file naming pattern. If `--out_dir` is omitted for `--shot_dir`, the
script writes to `./<shot>_tae_eae_split`.

For an existing CSV list:

```bash
python scripts/split_tae_eae.py \
  --input_csv training_labels/old_4shots_mixed_labels/all_modes.csv \
  --out_below_csv split_outputs/tae_like.csv \
  --out_above_csv split_outputs/eae_like.csv
```

The script preserves original CSV columns when present, appends the new split
scalars rounded to four decimal places, and also writes a full CSV with errors
and skipped rows. Modes with
missing / unreadable `datcon` files are written with `gap_region=error` and are
excluded from the two split output lists.

For headerless three-column inputs like `path,validity,family`, the script
infers those column names so the output CSVs and terminal summary include the
family sanity check automatically.

---

##  `label_modes_fast.py`

Script to go through all modes in a directory and sort them as `good` / `bad` / `skip`.

Label `skip` means that the mode will not be used for training AI models.

It saves labeled modes in `mode_labels.csv` and `mode_labels_clean.csv`.

### Usage

```bash
python scripts/label_modes_fast.py dir_name
```

where `dir_name` is something like `nstx_20113/N1`. Relative directories are
resolved under `--data_dir` or `$NOVA_DATA`; absolute directories are used
directly.

The mode-structure panel plots signed `xi_m(r)` profiles by default, matching
`viz/view_modes_csv.py`. Use `--abs` only when you want the older
`|xi_m(r)|` view. The panel plots all poloidal harmonics stored in each mode
file by default, and its title reports `plotted/total`. To reduce visual
crowding, use `--max-harmonics N`; this keeps the strongest `N` harmonics
ranked by `max_r |xi_m|`:

The subplot height ratios are passed through `gridspec_kw` for compatibility
with the older system Matplotlib available on some Flux nodes.
The mode-structure and continuum panels share an explicit normalized-radius
axis spanning `[0, 1]`; the harmonic-spectrum panel keeps its independent
stored-harmonic-index axis. The black dashed closest-approach marker and
purple dotted maximum-crossing marker are drawn through both radial panels.

```bash
python scripts/label_modes_fast.py nstx_135388/N5 \
  --data_dir "$NOVA_DATA" \
  --max-harmonics 80
```

```bash
python scripts/label_modes_fast.py nstx_135388/N5 \
  --data_dir "$NOVA_DATA" \
  --abs
```

For another device or a local data copy where the NSTX-U RF model is not
applicable, disable RF guidance:

```bash
python scripts/label_modes_fast.py shot_or_run/N1 \
  --data_dir /path/to/nova/data \
  --csv_out labels_new_device.csv \
  --no-rf
```

To keep RF guidance, provide a compatible RF model:

```bash
python scripts/label_modes_fast.py nstx_120113/N5 \
  --data_dir "$NOVA_DATA" \
  --rf-model models/nova_mode_classifier.joblib
```

To label only one mode family from a mixed directory, pass a split mode list.
The script still scans `mode_dir`, but only presents files whose resolved path
or shot/N/file suffix appears in the CSV:

```bash
python scripts/label_modes_fast.py nstx_120113/N5 \
  --data_dir "$NOVA_DATA" \
  --mode-list training_labels/tae_like_train.csv \
  --csv_out labels_tae_like.csv
```

Mode-list and resume matching intentionally use the full resolved path or the
`shot/N/file` suffix, not `N/file` alone. This avoids cross-shot collisions
when the same mode filename appears in multiple shots and one output CSV is
used across several reviews. The legacy `N/file` fallback is available as
`--allow-n-file-match` only for old lists that do not contain shot names.

Use `--pattern` if mode files are not named `egn*`.

### Controls

- Press `g` to save as good
- Press `b` to save as bad
- Press `s` to save as skip
- Press `u` to undo and go back to the previous mode
- Press `q` to quit

The script will restart from the first unsorted mode and append to the existing list.

RF classifier guidance is optional. By default the script tries to load
`nova_mode_classifier.joblib`; pass `--no-rf` to skip RF evaluation, or
`--rf-model` to select a different compatible model. If RF is enabled but the
model cannot be loaded, the script prints a warning and continues without RF.

If a `datcon#` file is located in the same directory, the script marks both
the legacy closest-approach location `R*` and the maximum-amplitude
continuum-boundary crossing `R*max`. It also shows the continuum gap and mode
frequency.

---

## `view_modes_csv.py`

Requires NumPy, SciPy, and Matplotlib; PyTorch and RF packages are not needed.
Direct execution locates shared repository modules without `PYTHONPATH`.
See the [Flux environment setup](../docs/platforms.md#rules-only) for one-time
installation and per-session activation.

Script to plot mode structures from a `name.csv` list.

Use the [self-contained viewer command](../docs/getting_started.md#view-modes-and-preserve-manual-corrections)
with an activated scientific Python environment. Platform helpers are optional
for data-path defaults and aliases.

Makes the same plots as `label_modes_fast.py` plus contour plots of `mode(r, m)`.
Relative paths in the CSV are resolved under `--base_dir`, which defaults to
`$NOVA_DATA`. Path headers may be `path`, `filepath`, `mode_path`, or the
sorter's portable `mode_key`; label headers include `label`, `validity`, and
audit-table `training_validity`. GOOD, BAD, and SKIP labels are displayed in
the figure title. The mode and continuum panels share
the normalized-radius x-axis. The black dashed `r*` closest-approach marker and
purple dotted `r* max crossing` marker extend through both panels so they can
be compared directly with mode-amplitude features.

On Flux, the path helper sets `$NOVA_DATA` to the separate `data_mixed`
training copy. To inspect updated live DiTw continua with a relative-path
CSV, pass `--base_dir "$NOVA_DITW_ROOT"`. Absolute CSV paths are used
unchanged, even when `--base_dir` is supplied. The full mode path appears
in the figure title; the continuum is loaded from `datcon<ntor>` beside
that mode. The displayed `nhar` is the number of harmonics in the `egn*`
file, so replacing only `datcon<ntor>` does not change it.

For positive mode frequencies, the continuum frequency axis is capped at
`2 * omega` when its automatic upper limit would exceed that value. This
keeps finite edge rises from compressing the useful part of the plot. The
title indicates when the cap applies. Press `y` to toggle the full range, or
start with `--full-continuum-scale` to disable the cap. This changes only the
display limits; continuum samples and crossing markers retain the shared
loader's treatment, including `datcon-monotonic-tail-v1`. Restart an already
running viewer after updating the code to load the repaired boundaries; no
new viewer flag is needed.

For the staged six-shot NSTX-U label list:

```bash
python "$NOVA_REPO/viz/view_modes_csv.py" \
  "$NOVA_REPO/training_labels/additions/tae_like_6new.csv" \
  --base_dir "$NOVA_DATA"
```

To see all options, run:

```bash
python "$NOVA_REPO/viz/view_modes_csv.py" -h
```

---

## Legacy RF shot sorter

- `legacy/rf_sort_shot.py` — old version; does not check close-frequency modes  
  For current production sorting, use `scripts/sort_shot_mixed.py --method rules`.
  The single-model successor is `scripts/sort_shot.py`.

The legacy entry point needs this checkout's `src/` on `PYTHONPATH`;
the examples below set this for the command only.

This script walks a shot directory like:

```text
.../nstx_123456/
```

It:

- finds `N1 ... N10` subdirectories (or whatever exists),
- scans all files matching `egn*` in each `N#`,
- runs the existing RF `joblib` classifier on each mode file,
- writes a per-shot CSV list: `path,label,p_good`,
- optionally moves bad modes into `N#/out/` (creating it if needed).

**Note:** threshold `= 0.5` means that the mode is bad if `p_good < 0.5`.

### Preview run

```bash
env PYTHONPATH="$NOVA_REPO/src" python legacy/rf_sort_shot.py /path/to/shot \
  --model models/nova_mode_classifier.joblib \
  --threshold 0.5 \
  --move_bad --dry_run
```

### Actual move

```bash
env PYTHONPATH="$NOVA_REPO/src" python legacy/rf_sort_shot.py /path/to/shot \
  --model models/nova_mode_classifier.joblib \
  --threshold 0.5 \
  --move_bad
```

For help, run:

```bash
env PYTHONPATH="$NOVA_REPO/src" python legacy/rf_sort_shot.py -h
```

---

## `sort_shot.py`

Legacy single-model interface that checks close-frequency clusters and writes
`cluster_report` suggestions of `KEEP` / `DROP`. The current production entry
point is `scripts/sort_shot_mixed.py --method rules`.

This script does the same as `rf_sort_shot.py` for sorting `GOOD` / `BAD`
modes, and in addition checks `GOOD` modes for frequency spacing. It can use
either the RF `.joblib` model or a raw / straightened / hybrid CNN `.pt` checkpoint.

By default, it writes `cluster_report.txt` and `cluster.csv` files in the shot directory.

### Usage

Without moving bad modes out:

```bash
python scripts/sort_shot.py --model models/nova_mode_classifier.joblib \
  --rel_freq_tol 0.02 shot_dir

python scripts/sort_shot.py --model models/nova_cnn_raw.pt \
  --rel_freq_tol 0.02 shot_dir
```

Or, to move bad modes into `/OUT/`:

```bash
python scripts/sort_shot.py --model models/nova_mode_classifier.joblib \
  --move_bad --rel_freq_tol 0.02 shot_dir
```

where:

- `rel_freq_tol` is the minimum allowed relative frequency spacing
- `shot_dir` is the shot directory

It will not actually move closely spaced modes, but it will list them in `cluster.csv` and write `cluster_report.txt` suggesting which modes should be kept / dropped.

For help, run:

```bash
python scripts/sort_shot.py -h
```

---

## `sort_shot_mixed.py`

Canonical shot-level workflow for mixed TAE/EAE runs. It does not move files.
Select the decision engine with `--method {rules,rf-cnn}`; `rules` is the
default.

Both methods:

- validate mode files and required continuum inputs,
- route valid modes into `tae_like`, `mixed`, and `eae_like` gap regions,
- send TAE-like plus mixed modes to the selected decision backend,
- apply their method-specific final-decision policy before duplicate handling,
- reuse the close-frequency structural comparison conventions, and
- write CSV audit tables, shot summaries, a frequency-cluster report, and
  method-specific diagnostics.

The default `--method rules` path loads the frozen
`tae_rules_production_v13` configuration. A rejection gate produces automatic
BAD. A mode passing all enabled gates retains the scientifically conservative
engine result `rule_decision=REVIEW` and
`rule_primary_reason=NO_GOOD_TEMPLATE`; the separately audited
`accept-as-good-v1` workflow policy then promotes that survivor to final GOOD.
Fingerprint-matched manual overrides are applied after this automatic policy.
Final-GOOD modes proceed to duplicate handling. Production v11 ranks
frequency/structure representatives by lowest `overall_rule_severity`, breaking
exact ties by mode key. No model checkpoint is loaded. Missing enabled-gate
severity retains every affected cluster member and reports the fallback.
Frozen v5-v10 presets retain RF p_good ranking and require a checkpoint for
deduplication; classifier-free severity columns are still emitted.

The explicit legacy `--method rf-cnn` path requires both `--rf_model` and
`--cnn_model`. It preserves the existing RF/CNN probabilities, fusion tiers,
weighted `p_avg` duplicate rank, evaluation reports, and plots. Model-specific
arguments are validated against the selected method; incompatible options fail
clearly rather than silently affecting a different backend.

Current operational note: deterministic rules are the production default.
The top-level RF and raw-CNN checkpoints were refit on the August 28, 2026
2,390-row, 14-shot snapshot of `training_labels/tae_like_train.csv`. They have
not been retrained on the current 2,327-row list and remain available for
explicit legacy comparisons. **NSTX-U G-case shots are a distinct AI-model regime**
because their narrow, strongly varying TAE gap gives sparse GOOD-mode labels
and weaker LOSO performance; this caveat applies to interpretation of the
legacy RF+CNN backend, not to method selection by omission.

Close-frequency duplicate handling enforces the frequency threshold pairwise
against the candidate representative before structure metrics can merge two
modes. This avoids chained clusters where several adjacent modes are close but
the first and last mode are separated by more than `--rel_freq_tol`. The
production v11 recipe uses severity to order the existing greedy resolver.
Changing rank can change representatives and, for non-transitive similarity
relationships, group membership. Frequency and structural matching criteria
remain unchanged. Legacy RF+CNN mode continues to rank with `p_avg`.

The main outputs are:

- `good_tae_final.csv`
- `good_tae_unchecked.csv`
- `bad_tae_like.csv`
- `flagged_tae_like.csv` (legacy RF+CNN only)
- `review_tae_like.csv` (rules only)
- `eae_like.csv`
- `rejected_modes.csv`
- `shot_summary.csv`

It also writes `tae_like_all.csv`, `shot_summary_wide.csv`,
`shot_summary_by_n.csv`, `frequency_cluster_report.txt`, and
`frequency_clusters.csv` for auditability. Rules mode additionally writes
`all_modes_rules.csv`, `rule_results.csv`, `final_classifications.csv`,
`review_tae_like.csv`, and manual-override provenance. Legacy RF+CNN mode
retains `all_modes_scored.csv`, `flagged_tae_like.csv`, score columns, and its
model diagnostics.

The final-mode CSVs include `rad_loc` and `rad_width`, the same normalized
radial centroid and RMS radial width used by the RF feature schema. In
`good_tae_final.csv`, these columns can be compared with beam-ion density
profiles to deprioritize edge-localized modes whose beam drive is expected to
be small.

When `--method rf-cnn` and `--label_csv` are provided for a labeled validation
shot, it also writes:

- `model_evaluation_report.txt` — RF-only, CNN-only, and combined-policy
  confusion matrices plus classification reports
- `model_evaluation_summary.csv` — compact metrics table
- `model_evaluation_rows.csv` — per-mode true/predicted labels and scores

`shot_summary.csv` is written as a human-readable two-column key/value file.
`shot_summary_wide.csv` keeps the same one-row table layout as
`shot_summary_by_n.csv` for scripts and spreadsheet workflows. Legacy RF+CNN
summaries call the pre-cluster count `n_good_before_clustering`; rules
summaries call it `n_final_good_before_clustering`. Both record
`n_final_good` as the count written to `good_tae_final.csv` afterward. Rules
summaries also identify the immutable rule configuration, the
`accept-as-good-v1` survivor policy, and `n_rule_survivors_accepted`.

Under `--method rf-cnn`, `flagged_tae_like.csv` is an overlapping QC list
rather than a mutually exclusive class: it contains scored TAE-side modes that
are borderline or show RF/CNN disagreement, so they may also appear in either
`good_tae_unchecked.csv` or `bad_tae_like.csv`.

The legacy RF/CNN fusion policy is RF-leaning with a high-confidence CNN
rescue:

```text
gold_good:          p_rf_good >= 0.7 and p_cnn_good >= 0.6
silver_good:        p_rf_good >= 0.5 and p_cnn_good >= 0.5
flagged_cnn_rescue: p_rf_good >= 0.4 and p_cnn_good >= 0.9
gold_bad:           p_rf_good <  0.2 and p_cnn_good <  0.2
silver_bad:         p_rf_good <  0.4 and p_cnn_good <  0.4
flagged_rf_only_good:
                     p_rf_good >= 0.5
fallback:           bad, flagged_borderline_or_disagreement
```

The CNN-rescue, RF-only-good, and fallback tiers are included in
`flagged_tae_like.csv`.

The RF-leaning policy was chosen from four-shot LOSO checks because RF was the
more stable held-out-shot ranker, while the CNN still provided useful
high-confidence rescues. The expanded 10-shot LOSO check gave the current
policy and RF-only the same aggregate accuracy (`0.9299`), with the combined
policy trading three extra false positives for three fewer false negatives.
Follow-up 13-shot and 7-shot LOSO checks support keeping the current full-set
RF and raw-CNN checkpoints for legacy E-like comparisons. Do not switch to a
G-shot policy from these defaults without a dedicated G-regime check.

With `--method rf-cnn --make_plots`, the RF and CNN per-`n` score histograms
are written side-by-side in `hist_p_good_by_n.png`. The
`rf_vs_cnn_pgood.png` diagnostic uses a two-panel view: a log-scaled binned
count-density panel to show how many modes pile up near score edges, and a
jittered tier-colored scatter panel with the legend outside the data region.

Under `--method rf-cnn`, `--cnn_model_kind` defaults to `auto`, so the sorter
can use raw, straightened, or hybrid CNN checkpoints that contain `model_type`
metadata. Pass `--cnn_model_kind cnn_raw`, `cnn_straightened`, or `cnn_hybrid`
only for older or ambiguous checkpoints.

For legacy training-set checks, pass
`--label_csv training_labels/tae_like_train.csv` or use `$NOVA_TRAIN_CSV`
after sourcing the path config.
Sorter output paths are matched to label paths by shot-relative suffix, so
absolute mode paths in the shot output can be compared with relative paths in
the training-label CSV. `--model_eval_threshold` controls the RF-only and
CNN-only evaluation threshold and defaults to `0.5`; the combined-policy
evaluation uses the actual `final_label` assigned by the fusion policy.

In legacy RF+CNN mode, `p_avg` is the weighted RF/CNN average used as the
duplicate-clustering score:

```text
p_avg = (rf_score_weight * p_rf_good + cnn_score_weight * p_cnn_good)
        / (rf_score_weight + cnn_score_weight)
```

Both weights default to `0.5`. They affect which candidate is retained during
close-frequency duplicate removal, not the RF/CNN fusion labels.

### Usage

Activate the [rules or AI environment for your platform](../docs/platforms.md)
first. Current rules sorting and its duplicate ranking need no AI packages.

For a production rules run, `--method rules` may be omitted because it is the
default. On Flux, first source the path helper and set the shot/output
variables in `tcsh`:

```tcsh
source configs/paths/nova_paths.flux.csh
setenv SHOT_NAME nstxuE205040A01t016
setenv NOVA_SORT_OUT /path/to/rules_output

python "$NOVA_REPO/scripts/sort_shot_mixed.py" \
  --method rules \
  --shot_dir "$NOVA_DITW_ROOT/$SHOT_NAME" \
  --out_dir "$NOVA_SORT_OUT/$SHOT_NAME"
```

Production v11 and later need no RF checkpoint, including for duplicate ranking.

To run the explicit legacy RF+CNN method on Flux:

```tcsh
python "$NOVA_REPO/scripts/sort_shot_mixed.py" \
  --method rf-cnn \
  --shot_dir "$NOVA_DITW_ROOT/$SHOT_NAME" \
  --rf_model "$NOVA_REPO/models/nova_mode_classifier.joblib" \
  --cnn_model "$NOVA_REPO/models/nova_cnn_raw.pt" \
  --cnn_model_kind cnn_raw \
  --out_dir /path/to/ai_output/$SHOT_NAME \
  --device cpu \
  --make_plots
```

At NERSC, Bash syntax applies. A production rules run is:

```bash
python scripts/sort_shot_mixed.py \
  --method rules \
  --shot_dir /path/to/nstx_135388 \
  --out_dir /path/to/sort_outputs/nstx_135388
```

An explicit legacy labeled-shot check is:

```bash
python scripts/sort_shot_mixed.py \
  --method rf-cnn \
  --shot_dir /path/to/nstx_135388 \
  --rf_model /path/to/nova_mode_classifier.joblib \
  --cnn_model models/nova_cnn_raw.pt \
  --out_dir /path/to/ai_outputs/nstx_135388 \
  --label_csv training_labels/tae_like_train.csv \
  --make_plots
```
When running outside the repository to check an old labeled shot, use
absolute script, checkpoint, label, and output paths:

```bash
python "$NOVA_REPO/scripts/sort_shot_mixed.py" \
  --method rf-cnn \
  --shot_dir "$NOVA_DATA/nstx_135388" \
  --rf_model "$NOVA_REPO/models/nova_mode_classifier.joblib" \
  --cnn_model "$NOVA_REPO/models/nova_cnn_raw.pt" \
  --out_dir /path/to/ai_outputs/nstx_135388 \
  --label_csv "$NOVA_TRAIN_CSV" \
  --make_plots
```

The TAE/EAE split uses the normalized `signed_delta` plus
`fraction_below_upper2` convention from `src/tae_eae_features.py`. `mixed`
modes stay on the TAE side for the selected decision method so marginal TAEs
are not lost.

---

## `build_accepted_catalog.py`

Combine installed per-shot final GOOD lists and registered human additions into the common **13-column**
[accepted-mode catalog](../catalogs/README.md), with portable paths and explicit
review status. From the repository root:

```tcsh
python scripts/build_accepted_catalog.py \
  --sort-root ../sort_outputs \
  --output catalogs/accepted_modes.csv
```

The exporter preserves the installed baseline and adds explicit reviewed GOOD
selections from `configs/catalog_addition_sources.csv`. It validates inventory coverage,
unique mode keys, selected GOOD flags, summary counts, shot/n/configuration
consistency and current invalid-input exclusions. It scans only direct shot
directories. No rules, models or raw-mode preprocessing are run; Python 3.10+
and the standard library suffice. It uses shared repository I/O/validity helpers.

Columns are `path,shot,family,ntor,omega,rad_loc,rad_width,rule_config,overall_rule_severity,manual_override,final_decision,review_status,acceptance_flag`.
The last column retains `SUSPICIOUS_SMOOTH_CROSSING` for this explicit review
category and is empty otherwise. Additions must exactly cover their human GOOD
decisions with matching fingerprints, reasons, and flags. Duplicate mode keys
across addition sources are rejected; an existing baseline key is updated once.
The exporter does not recluster or replace the per-shot sorter outputs.
Radius measurements and severity use four significant digits; omega retains
source precision and units. Missing historical severity remains blank. The
short preset appears in the catalog; full engine versions and source hashes
remain in the companion `.metadata.json`.

Review status uses [explicit evidence sources](../configs/catalog_review_sources.csv)
matched by input fingerprint, including human training labels and their saved
training-audit fingerprints. An unresolved human BAD/final GOOD disagreement
is `pending`, with details in `.review_conflicts.csv`; it does not silently
change selection. Applied manual GOOD overrides count as reviewed. Otherwise,
the inventory's pending-review status yields `pending`; missing per-mode
evidence yields `unknown`. Processing or training membership alone is not
visual approval. See the catalog README for scope and the current counts.

Successful runs update the CSV and companion files after validation, using
atomic writes per file. `--inventory` and `--review-sources` select alternate
metadata inputs. The exporter refuses to replace its source lists.
`--addition-sources` selects the explicit addition registry; its default includes
the December 7 human-reviewed smooth crossings. Metadata records both baseline
and addition provenance under `accepted-mode-catalog-v2`. The existing HDF5
exporter requires installed-selection equality and does not yet consume these
catalog-only additions; the published HDF5 handoff is unchanged.

## `compact_mode_csv.py`

Copy a wide `good_tae_final.csv` to a compact CSV using only Python's standard
library. From the repository root:

```tcsh
python scripts/compact_mode_csv.py /path/to/good_tae_final.csv
```

This creates `good_tae_final_minimal.csv` beside the input. To choose another
destination, add `--output /path/to/compact.csv`. An existing output is never
overwritten. Older exports may lack `overall_rule_severity`; the converter
reports this and leaves that output column blank (unavailable). All other
requested columns are required. Duplicate requested columns or malformed rows
produce a clear error.

The output contains exactly these columns, in this order:

```text
path,shot,n,ntor,nr,nhar,omega,gamma_d,rad_loc,rad_width,gap_region,rule_decision,overall_rule_severity,manual_decision
```

All rows, their order, numeric text, paths and blank values are preserved.
`rule_decision` remains the preliminary automatic verdict; `manual_decision`
is blank when no override was applied. The complete sorter CSV retains the
full audit evidence.

For the [December 7 NOVA-C supplement](../audits/smooth_crossing_review_20261207/README.md#nova-c-supplementary-input-lists),
use the separate per-shot input root `outputs/novac_additions_20261207/`.
Its 380 additions are absent from the original installed lists. The supplied
`good_tae_final_minimal.csv` files have the fourteen fields above plus
`final_decision` and `acceptance_flag`. Rerunning this compactor keeps only the
fourteen fields, so retain the flagged master list or preserve the two extra
columns in a custom reader. These modes have automatic `rule_decision=BAD`
and manual/final `GOOD`; do not filter them on the automatic verdict.

## Extended continuum noise gate and calibration

For a separate input-consistency check, the
[training N1 alignment audit](../audits/n1_training_alignment_20260910/README.md)
compares shared-loader continuum crossings with singularity radii in
frequency-matched NOVA `out_go`/`out_go_prev` records. It records missing/empty
or conflicting logs and compares N2 controls without changing mode labels,
rules, or input exclusions. The README provides scan, plot and viewer commands.
The [27-shot pilot follow-up](../audits/n1_pilot_alignment_20260910/README.md)
reuses the same measurements, adds explicit handling of live recalculations,
and records the new candidates for user review. Only the four user-confirmed
training N1 scopes have been added to the input registry.

**The full-database rollout remains paused** pending input-consistency review
and correction. The user-authorized [new twelve-shot comparison](../audits/pilot12_v11_20260910/README.md)
on E shots selected using N1/N2 audit evidence is complete: 6,697 inputs,
all nr=201, and 144 disagreements among 1,817 TAE-side modes. Both output sets
were installed, bringing checked membership to 39 at that time. The accepted
E202806A02t045 rules-only addition raised it to 40 on 2026-09-15; the
September 21 rules batch raised processed membership to 158, with its 118
new cases awaiting visual review. Unresolved input scopes
remain on hold. The [remaining-database audit](../audits/n1_database_alignment_20260910/README.md)
scans the other 159 inventory shots with N1/N2 controls, using
`audits/n1_database_alignment_20260910/check_database.py`. It preserves missing,
incomplete and changing-input cases, and reuses snapshots only after checking
source hashes and file inventories. The new scan contains 11,716 modes, all
nr=201, and 21 priority shot candidates. Its all-200 table includes the earlier
training/pilot snapshots with explicit provenance. No new rules, labels or
validity exclusions are applied by this audit. Commands and review lists are
in its README; `post_training_checked` retains its production-sorting meaning.

`audit_continuum_noise.py` measures signed `h=diff(mode,n=2)/4` energy in
each connected outside-TAE-gap region using shared preprocessing and
`src/continuum_noise.py`. Production v10 applies the separate final gate
`BAD_EXTENDED_CONTINUUM_NOISE` with inclusive cuts 0.01 / 0.20 / 0.04
(top-two ratio / local fraction / effective radial length). Frozen v5-v9
presets disable it. The audit command measures and compares hypothetical cuts
without changing classifications; supply all three cuts explicitly to `sweep`.
No RF/CNN predictions enter this diagnostic.

```tcsh
python scripts/audit_continuum_noise.py measure \
  --mode-list training_labels/tae_like_train.csv \
  --data-root "$NOVA_DATA" --cohort training \
  --out-dir outputs/review_continuum_noise_training --workers 4

python scripts/audit_continuum_noise.py sweep \
  --measurements outputs/review_continuum_noise_training/measurements.jsonl \
  --top2-min 0.005 0.01 0.02 --local-min 0.1 0.2 0.3 \
  --radial-length-min .02 .04 .06 --out-dir outputs/review_continuum_noise_training/sweep
```

`measure` requires a header-bearing CSV with `path` and optional `validity`
or `training_label`. Relative paths resolve against `--data-root`. Supply
`--baseline-csv` with a fingerprinted rules export or training-comparison CSV
to count newly rejected current survivors; without baseline decisions only
the independent label counts are meaningful. Saved rules columns in the
input manifest also provide a baseline. A supplied fingerprint mismatch
aborts; known-invalid inputs and EAE routing remain excluded and accounted
for. The output records every requested input in `mode_summary.csv`, region
metrics in `region_metrics.csv`, complete evidence in `measurements.jsonl`,
and source/input integrity information in `summary.json`. A failed run does
not replace the previous measurements; `sweep` verifies their completion/hash.

The reference denominator is the full-radius energy of the two strongest
individual harmonics, without adjacency constraints. The numerator uses all
harmonics. Energies use native trapezoidal node weights; regional masks are
applied to weighted nodes, without interpolating crossing endpoints. Only
complete three-point stencils within one above-upper or below-lower region
enter the candidate; crossing-straddling and unknown-neighbor stencils are
recorded separately. Unknown continuum samples split regions. Effective radial
and harmonic participation use squared sums divided by sums of squares;
harmonic extent is audit-only. The top-two ratio may exceed one.

`sweep` applies inclusive top-two ratio, local fraction, and effective radial
length cuts to the **same region**, then counts each mode once. Pass multiple
measurement files to keep training and batch cohorts separate. Use one value
per cut plus `--export-flags` for `flagged_modes.csv` with a qualifying witness.
It also writes `threshold_sweep.csv` and `sweep_inputs.json`. Measurements are
available at every supported native nr>=3, and the gate evaluates all of them.
`hf_out_radial_length = hf_out_radial_extent/(nr-1)` measures effective extent
in normalized radius. Only the high-pass operator remains grid-relative.
The v2 measurement schema adds length and removes the experimental nr=201
restriction; rerun `measure` before using v2 `sweep` on old v1 caches.

Production uses all three cuts in the same connected region. Harmonic
participation remains audit-only. Calibration flags in `sort_shot_rules.py`
are `--continuum_noise_top2_min`, `--continuum_noise_local_min`, and
`--continuum_noise_radial_length_min`; `--disable_extended_continuum_noise`
retains measurements while disabling the decision. Named presets reject
these overrides. Shot/per-n summaries record gate state and all three cuts.
See [`audits/continuum_noise_20260910/README.md`](../audits/continuum_noise_20260910/README.md)
for calibration and adoption evidence. The four-consecutive-flip gate is unchanged.

## Normalized gate severity

`src/rule_severity.py` exports `severity_features` in grouped rule schema v26
with severity schema v2, including the distributed-harmonic noise branch.
V11 introduced severity without changing its v22 rejection ruleset; v12 adds
the distributed-harmonic gate. Severity is a dimensionless margin
relative to the configured cuts, not p_good or an uncertainty probability.
For a large-is-bad condition use value/threshold; for a small-is-bad width use
threshold/max(width,1e-12), in the gate's native width units. Combine AND by
minimum and OR by maximum, then maximize over candidates. Components in an
AND expression always belong to the same peak, crossing, window, or region,
except the existing near-axis gate's explicitly independent mode amplitude.

CSV outputs include one `gate_severity_BAD_*` column for each of the thirteen
implemented gates (twelve enabled in production v13), plus
`overall_rule_severity=max(enabled gate severities)`,
`rule_margin=1-overall_rule_severity`, `nearest_gate`, `severity_complete`,
`severity_schema_version`, and `severity_config_sha256`. Named runs also
record `rule_configuration_name` and `rule_configuration_sha256` per row.
The nested report includes original values, thresholds, comparison operators,
component ratios, the severity witness, and the actual fired flag of every
gate, including gates after the first BAD reason.

Severity 1 is the threshold surface. Inclusive gates can fire **at 1**;
strict gates fire above 1. Preserve existing numerical tolerances and trust
`fired` for the exact decision. No severity is clipped to 1. A zero severity
may indicate an absent categorical prerequisite or zero measured defect;
`status` distinguishes this from disabled or unavailable evidence. Disabled
gates are null and excluded from the overall value. Unknown enabled-gate
severity makes overall severity/margin null, rather than rewarding missing
data. Normalization against a nonpositive configurable cut is undefined.

Geometry, true crossings, minimum flip counts, and approved physical
exceptions remain prerequisites. The crossing-window severity uses the
**window maxima**, not the interpolated point amplitude used by its smooth
exception. Each excused crossing is excluded before the regional maximum.
The interior-envelope gate honors both its continuum-extremum exception and
the v13 smoothness/footprint exception. The extended-noise gate uses top-two
energy ratio, local fraction, and radial length; harmonic participation remains
audit-only. The packet
margin uses the kth strongest opposite-sign turn's smaller adjacent step:
this measures weak packets continuously while preserving the required number
of turns. Axis/signed-spike margins include subthreshold local peaks, using
candidate geometry collected by the existing extractors.

See [the severity audit](../audits/rule_severity_20260910/README.md) for formulas
and the representative comparison. Shot-level margin distributions should be
compared using the same configuration and with missing-coverage counts; they
measure proximity to our cuts rather than calibrated shot quality.

## Deterministic rule sorting: production and calibration interfaces

The shared deterministic implementation comprises
`make_tae_like_list.py`, `tae_rule_engine.py`, and `sort_shot_rules.py`.
`sort_shot_mixed.py` now exposes it as the default production decision method,
while `sort_shot_rules.py` remains the conservative calibration and audit CLI.

For production runs:

```bash
python scripts/sort_shot_mixed.py \
  --method rules \
  --shot_dir /path/to/shot \
  --out_dir /path/to/rule_sort_output
```

The version-controlled configuration is
`configs/rules/tae_rules_production_v13.yaml`, stored as strict
JSON-compatible YAML so loading requires no additional package. It pins the
current v25 ruleset, routing thresholds, relative-frequency tolerance, all
gate thresholds, and these gate states:

- enabled: gates 1 (`BAD_AXIS_SPIKE`), 2 (`BAD_GRID_SCALE_SPIKE`), 2b
  (`BAD_GRID_SCALE_PACKET`), 2c (`BAD_NEAR_AXIS_GRID_OSCILLATION`), 4
  (`BAD_CONT_CROSS_WINDOW`), and 5
  (`BAD_EDGE_SPIKE`), plus the interior-envelope gate
  (`BAD_INTERIOR_UNRESOLVED_ENVELOPE`), followed by the calibrated interior
  harmonic-incoherence score (`BAD_INTERIOR_HARMONIC_INCOHERENCE`),
  crossing-tail gate (`BAD_CONTINUUM_CROSSING_TAIL`), axis-energy
  gate (`BAD_AXIS_ENERGY_CONCENTRATION`), and final extended continuum noise
  gate (`BAD_EXTENDED_CONTINUUM_NOISE`), followed by the continuum-independent
  distributed-harmonic gate (`BAD_DISTRIBUTED_HARMONIC_NOISE`);
- disabled: gate 3 (`BAD_CONT_CROSS`), while retaining its frozen latent
  threshold `W_star_max > 0.03` for possible future comparison.

Rules mode loads this configuration by default and does not permit a
config-owned threshold or gate override to retain the production-v13 identity.
`shot_summary.csv`, `shot_summary_wide.csv`, and `shot_summary_by_n.csv`
record `rule_configuration_name`, `rule_configuration_schema_version`,
`rule_configuration_sha256`, `continuum_preprocessing_version`, and the audited `accept-as-good-v1` survivor
policy. The policy changes only the workflow's automatic final decision:
`rule_decision=REVIEW` and `rule_primary_reason=NO_GOOD_TEMPLATE` remain
unchanged in the rule audit columns, while the survivor becomes final GOOD
before manual overrides and duplicate handling.

For rule development and threshold experiments, run the configurable
conservative workflow without a named configuration:

```bash
python scripts/sort_shot_rules.py \
  --shot_dir /path/to/shot \
  --out_dir /path/to/rule_sort_output
```

In this interface, modes that pass every gate remain final REVIEW. To audit
the exact frozen gate configuration without production promotion, add
`--rule_config tae_rules_production_v13` to the `sort_shot_rules.py` command.

`scripts/make_tae_like_list.py` also exposes an importable
`preprocess_shot()` interface and a standalone preprocessing CLI. Before any
mode is processed, it aborts the whole shot if a populated requested `N#`
directory lacks its `datcon#`. Other corrupt, nonfinite, or unusable inputs are
recorded individually as `INVALID`. Valid mixed modes stay in the TAE-side
list with `gap_region=mixed`; valid EAE-like modes are routed without a rule
decision.

`scripts/tae_rule_engine.py` is a pure per-mode interface. Its current
`tae-rules-axis-all-peaks-grid-highr-packet-turns-rle05-near-axis-grid-oscillation-cont-window-edge-interior-envelope-harmonic-incoherence-continuum-crossing-tail-smooth-crossing-window-extremum-clearance-axis-energy-concentration-extended-continuum-noise-distributed-harmonic-noise-secondary-edge-energy-peaks-footprint-exception-v25`
ruleset implements thirteen ordered BAD decisions, twelve enabled in v13,
treating the short-window packet
and near-axis oscillation screens as gates 2b and 2c so the established
gate-3/4/5 names remain stable. It still has no positive GOOD
template. Modes that do not fire any
gate return `REVIEW` with primary reason `NO_GOOD_TEMPLATE`. The first fired
gate supplies the BAD primary reason and the single entry in
`rule_triggered_rules`. Every gate's measurements and fired flag remain in
`severity_features`, including gates after that primary reason. Structured
features use deterministic JSON, with JSON `null` for missing values.

Before making a decision, the engine records the canonical 31
measurements and their crossing audit records in a grouped `rule_features`
object. Its rule-facing schema is `tae-rule-features-grouped-v26`, with
`source_feature_schema_version=rf_all_crossings_extremum_energy_31_v2`. The
groups are:

- `boundary_features.axis_energy_concentration`: enable state, four configured
  thresholds, native nr and axis sample count, maximum absolute/signed axis
  amplitude with stored harmonic index and radius, total radial energy,
  inner-energy fraction, and candidate status;

- `rf_standard_features`: the production 22, including `rad_loc`,
  `rad_width`, the mode-shape statistics, `gamma_d`, `ntor`, and the
  production continuum scalars;
- `crossing_features`: `n_cross`, `r_star_max`, `W_star_sum`,
  `r_star_high_shear`, `W_star_high_shear`, and
  `W_star_high_shear_sum`, plus independently selected amplitude and normalized
  energy winners from the configured neighborhood of all true crossings. The
  latter record the window widths, winning values, sample radii, associated
  crossing boundary/radius, harmonic index for amplitude, and sample distance
  from the crossing in grid intervals. The amplitude winner also records its
  signed four-neighbor RMS, available-neighbor count, and complete-stencil
  status;
- `crossing_records`: every lower/upper crossing with `boundary`, `r_cross`,
  `W_peak`, and `shear_weighted`, ordered by boundary and radius;
- `extremum_features`: `match_found`, `ext_dr`, `ext_df_gap`, and
  `ext_energy_frac`;
- `boundary_features.axis_artifact`: `r_ax`, configured candidate thresholds,
  candidate-found status, total local-peak count, amplitude- and
  width-qualified counts, the selected `axis_peak`, its zero-based
  `axis_peak_harmonic_index`, `axis_peak_r`, `axis_peak_is_local_max`, connected
  half-maximum width in normalized radius and grid intervals, outer edge, and
  whether the component includes `r=0`;
- `boundary_features.edge_artifact`: `edge_energy_local_peaks` records each
  edge W maximum, its fraction of global max(W), radius and full connected
  half-maximum geometry. The existing global fields remain unchanged: peak
  radius, inclusive edge-window status, connected full-grid half-maximum edges
  and widths, and outer-boundary touch status, plus the strongest individual
  edge harmonic's peak, zero-based stored harmonic index, local-maximum status,
  full-grid half-maximum edges and widths, and boundary-touch status for audit;
- `numerical_structure_features.grid_scale_spike`: whether a width-limited
  signed-lobe candidate was found, both radial width limits and their cutoff,
  the limit applied to the selected candidate, its absolute and signed peak
  amplitude, sign, zero-based stored harmonic index, radius, interpolated
  half-maximum edges and widths, and whether the component touches either
  radial boundary;
- `numerical_structure_features.grid_scale_packet`: the configured packet
  amplitude, adjacent-step, large-turn-count, window-span, and inclusive peak
  radius thresholds; all-radius turn-qualified, radius-qualified, and
  amplitude-qualified window counts; and the selected window's peak, stored
  harmonic index, radial and sample-index bounds, large-step and large-turn
  counts, maximum step, step RMS, total variation, unconstrained direction-
  and sign-change counts, and five signed sample values;
- `numerical_structure_features.near_axis_grid_oscillation`: the independent
  mode-level maximum amplitude over all harmonics at strict `r < 0.1`, every
  configured threshold, qualifying-run counts, and the strongest eligible
  single-harmonic strictly consecutive sign-flip run, including its stored
  harmonic, sample/radial bounds, peak, sign-flip count, `Q_s`, total
  variation, and step summaries;
- `numerical_structure_features.extended_continuum_noise`: native grid spacing,
  top-two reference energies and indices, per-region raw/HF energies and ratios,
  radial participation and normalized length, harmonic participation, stencil
  eligibility, gate cuts, and qualifying region witnesses;
- `numerical_structure_features.interior_harmonic_incoherence`: the inclusive
  core-energy fraction, base-2 adjacent-radius Jensen--Shannon divergence,
  radial-energy-weighted mean of the pointwise effective harmonic count,
  adjacent active stored-harmonic signed-profile coherence, active counts,
  resolution eligibility, and their combined incoherence score. It also
  retains audit-only whole-radius `W`-weighted effective count, whole-radius
  `G_3`, core-conditional `G_3`, and `B_3,core`; these do not participate in a
  decision;
- `resolution_features.interior_unresolved_envelope`: the global total-energy
  peak and connected FWHM reused from the edge-envelope calculation, the
  configured interior and exception limits, a separate continuum-extremum
  match searched through `r=0.50`, and whether that exception was applied.
  This leaves the established RF25/RF31 extremum search through `r=0.40`
  unchanged.

This calculates the same quantities used by RF feature experiments but does
not load an RF checkpoint or use an RF prediction. `signed_delta` and
`fraction_below_upper2` remain top-level family-routing audit columns and are
not duplicated in `rule_features`. A rule-feature extraction failure produces
`INVALID` with reason `RULE_FEATURE_EXTRACTION_FAILED`; unavailable values use
JSON `null`. If there are no crossings, the undefined crossing radii are null
and `crossing_records` is empty. If no inner extremum is detected,
`extremum_features.match_found` is false and the three extremum measurements
are null rather than the RF-only fallback tuple `(1, 1, 0)`.

NOVA mode radius and amplitude are already normalized. The loader and rule
outputs use the zero-based stored harmonic index and do not infer the physical
poloidal-`m` offset. The axis gate enumerates every absolute-harmonic local
maximum centered in the inclusive window `r <= r_ax`. Each connected
half-maximum component is measured on the complete radial profile. The
strongest candidate meeting both configured thresholds is selected, so a
larger rising flank or broad local peak cannot mask a narrower qualifying
artifact. When no candidate qualifies, the strongest raw window amplitude is
retained as fallback audit information.

Axis-gate configuration corresponds to:

```yaml
axis_artifact:
  r_ax: 0.03
  axis_amplitude_min: 0.2
  axis_width_max_grid: 10
```

The CLI names are `--axis_r_ax`, `--axis_amplitude_min`, and
`--axis_width_max_grid`. These calibrated values are active by default. Use
`--disable_axis_artifact` to calculate fallback axis-window features without
applying the BAD gate. If any local maximum meets the amplitude minimum and
maximum full-grid width, the strongest qualifying candidate returns `BAD` with
`BAD_AXIS_SPIKE` as the primary reason, taking precedence over later BAD
reasons. Any sufficiently narrow local maximum centered at `r <= 0.03` is
treated as a boundary artifact without a
morphology-family exception. The shot and
per-`n` summaries record the enable flag and exact configuration.

The second gate searches every stored harmonic across the complete radial grid
for positive local maxima and negative local minima. It measures each connected
half-maximum lobe on the signed profile, not on `abs(mode)`, so adjacent
opposite-sign samples cannot be merged into a falsely broad component. Among
lobes no wider than the configured limit, it records the strongest candidate.
One-sided local extrema at either radial endpoint are included.

Grid-scale-spike configuration corresponds to:

```yaml
grid_scale_spike:
  amplitude_min: 0.3
  width_max_grid: 1
  high_r_cutoff_r: 0.7
  high_r_width_max_grid: 0.75
```

Peaks at `r <= 0.7` use `width_max_grid`; peaks strictly above `0.7` use
`high_r_width_max_grid`. The cutoff belongs to the low-r branch, and both width
comparisons are inclusive. The CLI names are `--grid_scale_amplitude_min`,
`--grid_scale_width_max_grid`, `--grid_scale_high_r_cutoff_r`, and
`--grid_scale_high_r_width_max_grid`. When the strongest width-limited candidate meets
the amplitude threshold, the second ordered gate returns `BAD` with
`BAD_GRID_SCALE_SPIKE` as the primary reason when the axis gate has not fired. Use
`--disable_grid_scale_spike` to retain the configured-width measurements while
disabling this decision.

Gate 2b scans every complete short window of every stored harmonic. Its
provisional configuration is:

```yaml
grid_scale_packet:
  amplitude_min: 0.3
  step_min: 0.2
  min_large_turns: 3
  window_span_grid: 4
  peak_r_max: 0.5
```

A four-interval window contains five radial samples and three possible interior
turning points. Let `d[i] = A[i+1] - A[i]`. An interior sample is a large turn
only when both adjacent differences satisfy `abs(d) >= step_min` and their
signs oppose, `d[i-1] * d[i] < 0`. This counts sharp signed local maxima and
minima, including same-sign peaks separated by deep troughs, while excluding a
single steep but smooth rise and fall. When at least `min_large_turns` qualify,
the largest absolute sample in the window is at least `amplitude_min`, and
that sample is centered at the inclusive radius `r <= peak_r_max`, return
`BAD` with `BAD_GRID_SCALE_PACKET` before evaluating continuum gates.
The step and amplitude comparisons are inclusive; the direction reversal is
strict, so a zero step is not a turn. Turn-qualified windows are counted over
the complete radial grid for audit, while only radius-qualified windows can
become candidates. Window bounds and peak radius remain recorded. Raw
large-step, direction-change, and sign-change counts remain audit fields.
Override the settings with `--grid_scale_packet_amplitude_min`,
`--grid_scale_packet_step_min`, `--grid_scale_packet_min_large_turns`, and
`--grid_scale_packet_window_span_grid`, and
`--grid_scale_packet_peak_r_max`; use `--disable_grid_scale_packet` to retain
measurements without applying the decision.

Gate 2c targets relatively large grid-scale
oscillations near the magnetic axis:

```yaml
near_axis_grid_oscillation:
  peak_r_max: 0.1
  amplitude_min: 0.1
  min_consecutive_sign_flips: 4
  step_l2_min: 0.3
```

For each stored harmonic, split adjacent radial intervals into maximal runs
where every pair of nonzero samples changes sign. Do not bridge a zero sample
or one missing sign flip. Keep runs with at least four consecutive flips only
when the run's own largest absolute sample is at the strict radius `r < 0.1`.
For each such run define
`Q_s=sqrt(sum_i (A[i+1]-A[i])^2)` and select the largest single-run value;
never add runs or harmonics. Independently define
`A_peak=max_{h,r<0.1}|A_h(r)|`. The gate returns `BAD` with
`BAD_NEAR_AXIS_GRID_OSCILLATION` when `A_peak >= 0.10` and `Q_s >= 0.30`.
Both magnitude thresholds and the four-flip count are inclusive; both radius
tests are strict. The amplitude maximum and selected run may come from
different harmonics, which is recorded explicitly. Override the four settings
with the corresponding `--near_axis_grid_oscillation_*` options, or use
`--disable_near_axis_grid_oscillation` to retain evidence without applying the
decision.

The third gate uses the existing true lower/upper continuum crossings and
their pointwise radial energy. `W_star_max` is the maximum over crossing records
of `sum_h |mode_h(r_cross)|^2`, normalized by the maximum of that energy over
radius. Its provisional calibrated configuration is:

```yaml
continuum_crossing:
  w_cross_threshold: 0.03
```

When this gate is enabled and no earlier gate has fired, a mode with
`n_cross > 0` and `W_star_max > w_cross_threshold` receives primary reason
`BAD_CONT_CROSS`. It is disabled in production v13. The comparison is strictly
greater than the threshold. In the configurable calibration interface, override
it with `--w_cross_threshold`, or use `--disable_cont_cross` to retain the
crossing measurements without applying the decision. The shot and per-`n`
summaries record the crossing-gate enable flag and calibrated threshold.

The fourth gate samples the normalized mode arrays near every interpolated true
crossing. Its calibrated configuration is:

```yaml
continuum_crossing_window:
  half_width_grid: 2
  amplitude_min: 0.25
  w_min: 0.05
```

For each crossing, include radial samples satisfying
`abs(r_i - r_cross) <= half_width_grid * delta_r`. Across all such samples and
crossings, independently retain the largest individual-harmonic absolute
amplitude `cross_window_A_max` and largest peak-normalized total radial energy
`cross_window_W_max`, with the winning sample and crossing metadata for each.
For the amplitude-winning harmonic and radial sample `j`, calculate
`sqrt(mean((A[j]-A[j+i])**2))` using signed amplitudes at offsets
`i=-2,-1,+1,+2`. Require all four neighbors; otherwise record a null RMS and
mark the stencil incomplete. The winner can be shifted within the crossing
window, so its stencil can reach four grid intervals from the associated
crossing. This RMS is audit information only and does not alter the decision.

After `BAD_CONT_CROSS`, a mode with `n_cross > 0` returns `BAD` with
`BAD_CONT_CROSS_WINDOW` when either
`cross_window_A_max >= amplitude_min` or `cross_window_W_max >= w_min`. These
magnitude comparisons are inclusive. Override the settings with
`--cross_window_half_width_grid`, `--cross_window_amplitude_min`, and
`--cross_window_w_min`; use `--disable_cont_cross_window` to retain the
measurements while disabling this decision.

Production v7 adds a smooth-crossing exception to gate 4. At **each** crossing
whose window meets either rejection cutoff, interpolate every signed harmonic
to the exact crossing radius and take the largest absolute amplitude.
Excuse that window only when `A_cross < 0.2 AND K_c < 0.1` on nr=201.
K uses the same unscaled signed second-difference calculation as the tail
gate, with its own independent +/-4-grid stencil-center window. Both cuts
are strict; equality, undefined K, or another radial resolution cannot grant
the exception. Any other offending crossing still rejects the mode. Later
gates run normally after an exception, and earlier BAD decisions keep precedence.

The original window maxima remain in the output. Per-crossing amplitudes,
K, violations, exemption flags, counts, thresholds, and resolution status are
under `crossing_features.continuum_crossing_window_exception`. This is an
addition to the rule audit schema v19; RF/CNN feature schemas are unchanged.
Calibrate with `--cross_window_exception_amplitude_max`,
`--cross_window_exception_k_max`, `--cross_window_exception_half_width_grid`,
and `--cross_window_exception_calibrated_n_radial`, or use
`--disable_cross_window_exception` to retain measurements and reproduce the
original window decision. These options belong to a named configuration when
one is selected. For example:

```text
python scripts/sort_shot_rules.py --shot_dir /path/to/shot --out_dir /path/to/audit --disable_cross_window_exception
```

Frozen v5/v6 configurations remain supported and explicitly disable the
exception. They preserve their prior decisions while emitting current v26
audit metadata; exact historical exports require the earlier checkout.
On nr!=201 the original window gate remains fully active. This exception
does not add a skipped rejection gate to resolution warnings.

The fifth gate uses the global radial-energy envelope
`W(r)=sum_h |mode_h(r)|^2`, normalized by its global maximum. Its provisional
calibrated configuration is:

```yaml
edge_artifact:
  r_edge_min: 0.97
  edge_width_max_grid: 10
  secondary_peak_energy_min: 0.5
  secondary_peak_body_r_max: 0.9
```

After both continuum-crossing gates, a global or secondary local peak of
W=sum_h |xi_h|^2 with W_peak>=0.5*max(W), at `r >= r_edge_min`, and connected
energy FWHM no greater than `edge_width_max_grid` returns `BAD` with
`BAD_EDGE_SPIKE`. Width is measured at half of that peak's own height. Both half-maximum
edges are found on the complete radial grid. Secondary peaks additionally
require `max_h |xi_h(r_peak)| > max_{h,r<0.9} |xi_h(r)|`, using a strict
amplitude comparison and strict body-radius cutoff. The numerator is taken
at that W peak, not from a neighboring window. `edge_body_amplitude_max`
and each local peak's `peak_amplitude` preserve the evidence; severity includes
the amplitude/body component. The original global branch keeps its earlier
conditions. The strongest individual harmonic
within the same inclusive edge window is recorded for audit, but does not fire
this gate alone because physical edge-localized modes can contain narrow
shear-localized harmonics within a broader total envelope. Override the
settings with `--edge_r_min`, `--edge_width_max_grid`, and
`--edge_secondary_peak_energy_min`, and `--edge_secondary_peak_body_r_max`, or use
`--disable_edge_artifact` to retain the measurements without applying the
decision. Shot and per-`n` summaries record enable state and thresholds for all
existing BAD decisions.

The interior-envelope gate reuses that same global total-energy envelope; it never measures
an individual harmonic:

```yaml
interior_unresolved_envelope:
  peak_r_max: 0.5
  width_max_grid: 2
  extremum_r_min: 0.03
  extremum_r_max: 0.50
  ext_dr_max: 0.02
  ext_df_gap_min: 0.001
  ext_df_gap_min_inclusive: false
  ext_df_gap_max: 0.04
  footprint_exception:
    enabled: true
    spikes_fraction_max: 0.5
    local_hf_fraction_max: 0.05
    window_dr: 0.05
```

After the axis, signed-spike, packet, crossing, crossing-window, and edge
gates, a mode with global connected total-energy FWHM
at most two grid intervals and global energy peak at the inclusive radius
`r <= 0.5` returns `BAD_INTERIOR_UNRESOLVED_ENVELOPE`, unless a gate-specific
continuum-extremum match satisfies both `ext_dr <= 0.02` and
`0.001 < ext_df_gap <= 0.04`. The lower comparison is strict: equality
at 0.1% fails the exception; the 4% upper comparison stays inclusive. Clearance
is divided by mode frequency. There is no added minimum-width floor.
`ext_df_gap_min_inclusive` is recorded in grouped features and as
`interior_envelope_ext_df_gap_min_inclusive` in shot/per-n summaries. Frozen
v5-v7 presets retain the original inclusive zero lower bound. For legacy
calibration, `--interior_envelope_ext_df_gap_min_inclusive` restores the
inclusive comparison at the chosen `--interior_envelope_ext_df_gap_min`.
Candidate extrema are centered in the inclusive
interval `0.03 <= r <= 0.50`; this search is separate from the experimental RF
extremum feature and therefore does not change RF checkpoint semantics. The
connected FWHM is local to the tallest unsmoothed `W(r)` component, so the
production gate deliberately remains restricted to interior peaks. Override
the settings with `--interior_envelope_peak_r_max`,
`--interior_envelope_width_max_grid`,
`--interior_envelope_extremum_r_min`,
`--interior_envelope_extremum_r_max`, `--interior_envelope_ext_dr_max`,
`--interior_envelope_ext_df_gap_min`, and
`--interior_envelope_ext_df_gap_max`; use
`--disable_interior_unresolved_envelope` to retain evidence without applying
the decision.

Production v13 adds an independent smoothness/footprint exception to this
gate: `F_spikes < 0.50 AND Q_local < 0.05`. F_spikes is integrated W in the
union of disjoint regions above **half the global W maximum**, selecting
regions no wider than the configured two native intervals with peak r<=0.5,
divided by full-domain integrated W. Endpoints are interpolated and partial
cells are included. This measures energy concentration, not peak amplitude.

Q_local is the largest high-pass/raw-energy ratio in windows of nominal
width 0.05 centered on the global W peak and each selected region's peak.
Use the shared signed `diff2(xi)/4` operator without a continuum mask;
only stencils wholly inside the same window contribute. The denominator
integrates all raw W in that window with trapezoidal endpoint weights.
Both thresholds are strict, and all other gates retain their decisions.
An unresolved window or zero mode energy cannot grant the exception.
Evidence, bounds, thresholds and exemption flags are recorded under
`resolution_features.interior_unresolved_envelope.footprint_exception`.
An exempted interior gate has zero severity; other gate severities still
determine the overall score and duplicate selection.

For calibration, use `--interior_envelope_footprint_spikes_fraction_max`,
`--interior_envelope_footprint_local_hf_fraction_max`,
`--interior_envelope_footprint_window_dr`, or
`--disable_interior_envelope_footprint_exception`. These values belong to
the configuration when a named preset is selected. Frozen v5-v12 disable
the exception. Example:

```text
python scripts/sort_shot_rules.py --shot_dir /path/to/shot --out_dir /path/to/audit --disable_interior_envelope_footprint_exception
```

See the [calibration definitions](../audits/envelope_footprint_20260913/README.md)
and [full v13 regression](../audits/morphology_v13_20260913/README.md).

The interior harmonic gate measures incoherent activity in the interior without
claiming that its physical cause is random noise:

```yaml
interior_harmonic_incoherence:
  core_r_max: 0.5
  active_core_energy_fraction_min: 0.005
  max_lag_grid: 5
  score_threshold: 0.1
  calibrated_n_radial: 201
```

At each radial sample, let `W_i = sum_h A_hi^2` and
`p_hi = A_hi^2 / W_i`. The pointwise effective harmonic count is
`N_eff(i) = 1 / sum_h p_hi^2`; therefore it measures simultaneous harmonic
participation at one radius, not the total number of rows used by a coherent
ridge across all radii. Over the inclusive core `r <= 0.5`, the gate records
the `W_i`-weighted mean `N_eff_core` and the base-2 Jensen--Shannon divergence
`J_core` between consecutive `p(:,i)` distributions, weighted by
`sqrt(W_i W_(i+1))`.

The grouped audit also records the following participation summaries using
only samples with `W_i > 0` and the fixed strict reference `N_eff(i) > 3`:

```text
N_eff_global = sum_i W_i N_eff(i) / sum_i W_i
G_3_global   = sum_i W_i I[N_eff(i) > 3] / sum_i W_i
G_3_core     = sum_{r_i<=0.5} W_i I[N_eff(i) > 3]
               / sum_{r_i<=0.5} W_i
B_3_core     = sum_{r_i<=0.5} W_i I[N_eff(i) > 3] / sum_i W_i
```

The JSON keys spell out these definitions rather than relying on the short
symbols. `G_3_core` is null when the core has zero energy; `B_3_core` is zero
when total energy is positive but core energy is zero. All four derived values
are null for a zero-energy mode. No unweighted radial maximum or hard
`W/W_max` support cutoff is used. These are audit features only: the fixed
reference is not a gate threshold, has no CLI/config override, and cannot
change `candidate_found`.

For the coherence term, a stored harmonic row is active when its integrated
core energy fraction is at least `0.005`. Only adjacent stored-index pairs
with both rows active are compared; inactive gaps are never bridged. For each
pair, `C_adj` uses the maximum absolute uncentered cosine of the two signed
core profiles over integer radial lags from `-5` through `+5`, recomputing
both norms on the overlap. Pair values are weighted by the geometric mean of
the two integrated core energies. The stored row order is used directly; no
physical poloidal-`m` offset is inferred.

The combined score is
`S_inc = f_core * J_core * N_eff_core * (1 - C_adj)`. After all earlier BAD
decisions, a mode returns `BAD_INTERIOR_HARMONIC_INCOHERENCE` only when
`S_inc > 0.10`; equality passes. Zero core energy, no usable adjacent radial
pair, or no adjacent active harmonic pair leaves the undefined terms as JSON
`null` and never rejects. Because adjacency and lag are native-grid
measurements, the frozen threshold applies only at `n_radial=201`; other
resolutions retain the measurements with `resolution_eligible=false` and fail
open. Override the settings with the five
`--interior_harmonic_*` options, or use
`--disable_interior_harmonic_incoherence` to retain the full evidence without
applying the decision. Shot and per-`n` summaries record all five settings plus
the counts of resolution-eligible and resolution-ineligible evaluated modes.

The `continuum_crossing_tail` gate applies:

```text
E_h = integral_0^1 A_h(r)^2 dr
E_total = sum_h E_h
T_2 = E_tail / (E_h1 + E_h2)
K_c = sqrt(sum_(h,i in I_c) (A[h,i+1]-2*A[h,i]+A[h,i-1])^2
           / sum_(h,i in I_c) A[h,i]^2)
IF n_radial == 201 AND K_c > 0.4 AND T_2 > 0.035 at the SAME crossing
THEN BAD_CONTINUUM_CROSSING_TAIL
```

The reference harmonics h1 and h2 have the largest full-domain integrated
energies; no adjacency constraint or physical-m offset is imposed. All tail
harmonics remain in the numerator. T_2 can exceed one; it is a ratio to a
reference pair, not a total-energy fraction. The tail side is inner when the
crossing lies strictly inside the global W peak, and outer otherwise.
Integrate piecewise-linear W with the crossing inserted as an endpoint.
Overlapping cumulative tails at different crossings are never added.
The K window includes complete stencil centers satisfying
`abs(r_i-r_cross) <= 4*delta_r`; the signed stencil can extend one interval
beyond that window. There is no smoothing or division by delta_r squared.
Undefined K or energy ratios cannot reject. All lower/upper crossings are
retained under `crossing_features.continuum_crossing_tail.records`, alongside
the total/reference energies, strongest harmonic indices, resolution status,
qualifying count, and a witness selected from crossings satisfying both cuts.
The unchanged six shared crossing scalars and original `crossing_records`
keep their schemas; RF features and model inputs are unchanged.

The native-grid calibration applies only at 201 radial samples. Other
resolutions retain evidence with `resolution_eligible=false` and cannot fire
this gate. Both cutoffs are strict; equality passes. It runs after all earlier
BAD decisions. Calibration options are `--continuum_crossing_tail_k_min`,
`--continuum_crossing_tail_top2_ratio_min`,
`--continuum_crossing_tail_half_width_grid`, and
`--continuum_crossing_tail_calibrated_n_radial`; use
`--disable_continuum_crossing_tail` for evidence without this decision.
Shot and per-n summaries include the enable state, all four settings, and
eligible/ineligible counts. Named configurations prohibit these overrides.
The frozen production-v5 preset enables this gate; v4 remains a historical
preset requiring its corresponding checkout.

The `axis_energy_concentration` gate, introduced in v9, remains enabled in v10:

```text
A_axis = max_(h, native r_i <= 0.015) |xi_h(r_i)|
W(r) = sum_h |xi_h(r)|^2
F_inner = integral_0^0.05 W(r) dr / integral_0^1 W(r) dr
IF A_axis > 0.5 AND F_inner > 0.5
THEN BAD_AXIS_ENERGY_CONCENTRATION
```

It runs after all earlier rejection gates; their reasons and exceptions are
unchanged. Both cuts are strict, so equality passes. There is no width,
local-maximum, harmonic-adjacency, or continuum-extremum requirement. Use
all stored harmonics in the energy integral, with the shared piecewise-linear
W integration and exact endpoints. No volume/Jacobian weighting is added.
A zero total energy leaves the fraction undefined and cannot qualify.

Both windows are specified in normalized radius. The amplitude maximum uses
native samples, with radius equality included, and the energy endpoint can
fall between samples. The gate runs at every nr without a resolution-based
skip; its scientific calibration used nr=201. Measurements, peak harmonic
index/radius, sample count, and thresholds are recorded in
`boundary_features.axis_energy_concentration`, including for disabled runs.

Calibration options are `--axis_energy_amplitude_r_max` (0.015),
`--axis_energy_amplitude_min` (0.5), `--axis_energy_r_max` (0.05), and
`--axis_energy_fraction_min` (0.5). `--disable_axis_energy_concentration`
disables the decision while preserving its measurements. Named v5-v8
presets explicitly disable the gate and retain their earlier decisions;
new exports still use the v26 audit schema. Shot/per-n summaries record
`axis_energy_concentration_gate_enabled` and all four `axis_energy_*` values.
For example, a conservative calibration run retaining only its evidence is:

```text
python scripts/sort_shot_rules.py --shot_dir /path/to/SHOT --out_dir /path/to/audit --disable_axis_energy_concentration
```

Unsupported native grids are reported prominently by the shared workflow,
including `sort_shot_mixed.py --method rules`. If either enabled
resolution-dependent gate excludes an evaluated TAE-side mode, stderr names
the gate, required and observed `nr`, and affected counts. The same message
is saved to `resolution_warnings.txt`; `resolution_warnings.csv` lists exact
mode keys, paths, fingerprints, resolutions, gates, and rule/final decisions.
Both reports are replaced on every run, clearing stale warnings when no
inputs are affected. Intentionally disabled gates do not produce these
warnings. Other enabled gates still run, and sorting continues on native
mode profiles. Under `accept-as-good-v1`, surviving affected modes can still
become GOOD despite partial screening; the warning explicitly states that
policy and counts affected GOOD modes. This reporting does not alter any
frozen gate or survivor decision.

Main outputs retain compatible `sort_shot_mixed.py` names where their meaning
still applies:

- `tae_like_all.csv`, `eae_like.csv`, `bae_like.csv`, and `rejected_modes.csv`;
- `bad_tae_like.csv`, `good_tae_unchecked.csv`, and `good_tae_final.csv`;
- `shot_summary.csv`, `shot_summary_wide.csv`, and `shot_summary_by_n.csv`;
- `frequency_cluster_report.txt` and `frequency_clusters.csv`.

Deterministic/manual semantics use these new names:

- `all_modes_rules.csv` replaces the ML-specific `all_modes_scored.csv`;
- `rule_results.csv` preserves preliminary TAE-side rule results;
- `final_classifications.csv` preserves both rule and final decisions;
- `review_tae_like.csv` is a mutually exclusive REVIEW list rather than the
  overlapping ML-QC `flagged_tae_like.csv`;
- `manual_overrides.csv` records reusable adjudication provenance and is
  header-only when unused.

In the production `sort_shot_mixed.py --method rules` output,
`review_tae_like.csv` normally has no automatic survivors because
`accept-as-good-v1` promotes them to final GOOD. It remains a valid output for
manual REVIEW decisions and survivors held back by stale or ambiguous supplied
overrides. In `sort_shot_rules.py`, pass-all-gates modes remain in this file
unless adjudicated.

Every CSV is written with headers even when empty. Rows are ordered by shot,
`ntor`, frequency, and mode filename. Summary reason counts use exactly one
primary reason per mode; `rule_triggered_rules` is retained only as per-mode
audit detail.

### Manual adjudication

For a production rules result, use `--adjudication review`. Candidate selection
uses the preserved preliminary `rule_decision`, so automatic survivors remain
eligible even though their final decision is GOOD:

```bash
python scripts/label_modes_fast.py /path/to/shot \
  --mode-list /path/to/rule_sort_output/final_classifications.csv \
  --csv_out /path/to/manual_overrides.csv \
  --adjudication review \
  --reviewer REVIEWER_ID \
  --no-rf
```

Use `--adjudication all` only when gate-rejected BAD rows should also be
inspected. Adjudication requires signed harmonics, `--no-rf`, and a nonempty
manual reason for each `g`/`b`/`r` decision. It calculates a SHA-256 fingerprint
from the current mode and corresponding `datcon#` contents.

For a batch sharing the same acceptance reason, pass
`--good-reason "SUSPICIOUS_SMOOTH_CROSSING"`. Each explicit `g` decision then
saves that reason without a second prompt; `b` and `r` still require individual
reasons. This option is valid only with `--adjudication` and does not prelabel
any mode. Decisions are entered in the terminal followed by Enter. The reason
is preserved in the standard override schema and detailed sorter outputs;
the accepted catalog also retains the suspicious-crossing tag in its
`acceptance_flag` field for registered reviewed additions.

Adjudication can span multiple shots: use the data root as `mode_dir`, with
`--data_dir` or `$NOVA_DATA` resolving relative manifest paths. It reads the
manifest directly without recursively scanning that root. Existing matching
GOOD/BAD/REVIEW records are skipped when resuming. See the
[459-mode smooth-crossing review package](../audits/smooth_crossing_review_20261207/README.md)
for a complete Flux command and the completed flagged-acceptance workflow.

Rerun the production sorter to apply the override file reproducibly after its
automatic survivor policy:

```bash
python scripts/sort_shot_mixed.py \
  --method rules \
  --shot_dir /path/to/shot \
  --out_dir /path/to/rule_sort_output \
  --manual_overrides /path/to/manual_overrides.csv
```

Use the same `--manual_overrides` option with `sort_shot_rules.py` when
rebuilding a conservative audit instead.

The sorter rejects empty reasons and applies only unique overrides whose stored
fingerprint matches current inputs. Stale, ambiguous, ineligible, and unmatched
override counts are reported. A stale or ambiguous supplied override on an
otherwise accepted survivor changes its final decision to REVIEW and sets
`decision_source=override_review_required`, excluding it from the GOOD lists.
The summary stores the SHA-256 of the exact override file used.

An explicit `manual_decision=BAE` is also supported in the same override CSV
schema for a user-adjudicated beta-induced AE. A valid override sets
`final_decision=BAE` and `gap_region=bae_like`, writes the mode to
`bae_like.csv`, and excludes it from every TAE/GOOD/BAD selection list.
The complete/final audit retains it, and `rule_results.csv` preserves its
automatic routing and rule evidence. Shot/per-n summaries report
`n_bae_like`. Fingerprint, uniqueness and eligibility checks are the same as
for quality overrides; neither INVALID nor EAE-routed inputs can be revived.
The automatic split still uses the upper TAE boundary. BAE is a manual
classification, with no new automatic gate or change to frozen thresholds.
The interactive g/b/r keys remain quality decisions; prepare BAE entries
explicitly in the override CSV and pass it through `--manual_overrides`.

### Final-GOOD production deduplication

Production v11 uses the lowest `overall_rule_severity` within the existing
frequency/structure matching procedure. Exact ties use portable mode key order.
`duplicate_rank_score` is the nonnegative severity (lower is preferred), with
`duplicate_rank_source=rule_severity` and `LOWEST_OVERALL_RULE_SEVERITY` as the
selection reason. Gate/manual/final decisions remain unchanged. No RF or CNN
model is loaded. Missing enabled-gate severity retains the affected cluster
with `SKIPPED_SEVERITY_UNAVAILABLE`; shot summaries report the ranking method,
complete/unavailable severity counts, and duplicate-processing status.
Frozen v5-v10 presets retain `rf_p_good` ranking, requiring `--rf_model` to
deduplicate; missing/scoring-failed RF checkpoints keep their old fallbacks.

---

## Training-shot provenance audit: `audit_training_provenance.py`

Use this read-only audit before relabeling, retraining, or replacing local shot
data when the same NOVA filenames may have been recalculated in a shared shot
database. It compares the shots named by the selected training CSV across a
training snapshot and a reference tree. The scoped payload is:

- every `N*/egn*` mode file in the union of both trees;
- active `N*/datconN` continuum files;
- preserved training-side `datconN_old` backups, paired with reference
  `datconN`; and
- optional `datcon_gf.txt` auxiliary files.

Run-directory executables, plots, and logs are deliberately excluded. Mode and
continuum identity is determined by SHA-256, not filename, size, or timestamp.
Changed same-name modes are also parsed to record `omega`, damping, array
shape, classifier-used mode-structure equality, and maximum absolute mode
difference.

On Flux, source the `tcsh` path config to set `NOVA_DATA`, `NOVA_DITW_ROOT`,
and `NOVA_TRAIN_CSV`. To compare another training snapshot, override
`NOVA_DATA` after sourcing:

```tcsh
source configs/paths/nova_paths.flux.csh
python scripts/audit_training_provenance.py \
  --training-root "$NOVA_DATA" \
  --reference-root "$NOVA_DITW_ROOT" \
  --train-csv "$NOVA_TRAIN_CSV" \
  --out-dir audits/training_provenance/YYYY-MM-DD_flux_vN
```

Use a new dated/versioned output directory for each frozen comparison. The
script refuses to overwrite known artifacts unless `--replace` is passed.
Outputs are:

- `file_manifest.csv` — complete scoped inventory, hashes, timestamps, labels,
  and changed-mode diagnostics;
- `differences.csv` — all non-identical or missing file pairs;
- `shot_summary.csv` — per-shot canonical-mode, all-mode, and continuum counts;
- `report.md` — concise human-readable findings;
- `run_metadata.json` — schema, exact roots/options, training-list hash, audit
  script hash, and artifact hashes; and
- `SHA256SUMS` — integrity hashes for the generated artifact set.

The first retained Flux audit is
`audits/training_provenance/2026-08-20_flux_v1/`. It uses schema
`nova-training-provenance-v1` and covers all 15 shots and 2900 rows in
`training_labels/tae_like_v2_nonG.csv`.

---

## `run_loso_10.py`

Driver for leave-one-shot-out checks over all shots in the selected training
CSV. The filename is historical; with the current `tae_like_train.csv` it
creates 14 folds because Q62 is suspended. It:

- creates one `train.csv` and `test.csv` split per held-out shot from
  the selected `--train_csv` list,
- retrains RF once per fold,
- retrains raw CNN once per fold,
- runs `sort_shot_mixed.py --method rf-cnn` on the held-out shot with
  `--label_csv`, and
- aggregates RF-only, CNN-only, and combined-policy metrics.

For the non-G / NSTX-U E-like production-regime comparison, use
`--train_csv training_labels/tae_like_train_7.csv`; this derived list excludes
all `nstxuG*` shots and creates 7 LOSO folds.

Small split/evaluation files are written under `outputs/loso_<N shots>/` by
default. Model checkpoints and training logs are written under
`$NOVA_RUN/<output-name>`, or `$SCRATCH/nova_s/<output-name>` when `$NOVA_RUN`
is not set. For parameter comparisons, use separate output/work roots.

Raw-CNN `M_target` / batch-size comparison on the selected training list:

These examples use the current 14-shot list. Historical 13-shot results used
the pre-B12 snapshot; reproducing them also requires that exact training CSV
and matching inputs/code, not only the old hyperparameters.

```bash
# From inside an interactive GPU allocation.
cd "$NOVA_REPO"
source configs/paths/nova_paths.nersc.sh

python -u scripts/run_loso_10.py \
  --steps all \
  --out_root outputs/loso_14_M54 \
  --work_root "$SCRATCH/nova_s/loso_14_M54" \
  --cnn_launch srun \
  --cnn_device cuda \
  --sort_device cpu \
  --cnn_batch_size 8 \
  --cnn_m_target 54 \
  --cnn_cache_data

python -u scripts/run_loso_10.py \
  --steps all \
  --out_root outputs/loso_14_M100 \
  --work_root "$SCRATCH/nova_s/loso_14_M100" \
  --cnn_launch srun \
  --cnn_device cuda \
  --sort_device cpu \
  --cnn_batch_size 8 \
  --cnn_m_target 100 \
  --cnn_cache_data
```

NERSC batch run with the current defaults:

```bash
cd "$NOVA_REPO"
export LOSO_TAG=loso_14_M100_bs32
sbatch scripts/run_loso_10.sbatch
```

The raw-CNN default `M_target` is now 100, and the LOSO driver defaults to
`--cnn_batch_size 32`. The historical `outputs/loso_13_M100` comparison used
`--cnn_batch_size 8`; `outputs/loso_13_M100_bs32` repeats the M100 LOSO check
with batch size 32. The Slurm wrapper's default `LOSO_TAG` is
`loso_13_M100_bs32`; it is a historical directory name, not a fold-count
setting. The example overrides it for the current list. To reproduce older
M54 or M100 batch-8 runs, pass `--cnn_batch_size 8` and the desired
`--cnn_m_target` explicitly, along with the original training snapshot.

Generic interactive run after a GPU allocation:

```bash
salloc --nodes 1 --qos interactive --time 4:00:00 --constraint gpu --gpus 1 --account m314_g
cd "$NOVA_REPO"
source configs/paths/nova_paths.nersc.sh
python -u scripts/run_loso_10.py \
  --steps all \
  --cnn_launch srun \
  --cnn_device cuda \
  --sort_device cpu \
  --cnn_cache_data
```

Useful partial/resume commands:

```bash
# Only create the fold split lists.
python scripts/run_loso_10.py --steps split --out_root outputs/loso_14_M100_bs32

# Resume a failed run without repeating completed RF/CNN/sort folds.
python scripts/run_loso_10.py \
  --steps all \
  --out_root outputs/loso_14_M100_bs32 \
  --work_root "$SCRATCH/nova_s/loso_14_M100_bs32" \
  --skip_existing \
  --cnn_launch srun \
  --cnn_device cuda

# Re-aggregate after manually rerunning one fold. Pass the same CNN options
# used by the original run if it did not use the current defaults.
python scripts/run_loso_10.py \
  --steps aggregate \
  --out_root outputs/loso_14_M100_bs32 \
  --cnn_m_target 100 \
  --cnn_batch_size 32
```

Main aggregate outputs:

- `outputs/<run-name>/loso_split_counts.csv`
- `outputs/<run-name>/loso_model_evaluation_summary.csv`
- `outputs/<run-name>/loso_model_evaluation_totals.csv`
- `outputs/<run-name>/loso_shot_summary.csv`
- `outputs/<run-name>/run_config.json`

Per-fold sorter outputs live under
`outputs/<run-name>/folds/<heldout-shot>/sort_shot_mixed/`.

---

## `utils/merge_lists.py`

Merges multiple training CSV file lists into a single master list, fixes relative paths by prepending shot-specific base directories, removes duplicates, and keeps only `good` / `bad` labels (newer labels override older ones).

### Example

To create a common list from separate shots:

```bash
python utils/merge_lists.py train_master.csv \
  old_train_list.csv \
  nstx_120113_labels.csv@/path/to/data/nstx_120113 \
  nstx_135388_labels.csv@/path/to/data/nstx_135388 \
  nstx_141711_labels.csv@/path/to/data/nstx_141711
```

Here `old_train_list.csv` is from one NSTX-U shot.

To check the number of `good` / `bad` labels in the CSV list, use:

```bash
awk -F, '{print $2}' train_master.csv | sort | uniq -c
```

---

## `rf_oof_check.py`

This script:

- reads a labeled training CSV such as `training_labels/tae_like_train.csv` (`path,validity` or `path,label`, with or without a header row)
- loads each mode + extra scalars (`omega`, `gamma_d`, `ntor`)
- builds `X` using `compute_features_for_mode(mode, extra_info=...)`
- runs OOF using `StratifiedKFold`

It writes:

- full OOF table: `path,manual_label,p_good_oof,oof_pred`
- a `suspects` file ranked by confidence: only strong disagreements  
  (default: good but `p < 0.2`; bad but `p > 0.8`)

It also prints a confusion matrix based on OOF predictions at threshold `0.5`.

### Usage

```bash
python scripts/rf_oof_check.py training_labels/tae_like_train.csv \
  --model_in models/nova_mode_classifier.joblib \
  --out_oof oof_table.csv \
  --out_suspects oof_suspects.csv \
  --thr_low 0.2 --thr_high 0.8
```

For help, run:

```bash
python scripts/rf_oof_check.py -h
```

This diagnostic does not modify the saved model. Retrain with
`rf_train_classify.py` only if adopting a revised training list or recipe.

---

## `utils/find_rf_disagreements.py`

This utility needs `src/` on `PYTHONPATH` and `$NOVA_DATA` for relative mode
paths. Use the standard 22-feature RF checkpoint with this utility; it does
not expose the experimental feature-schema switches.

### Usage

```bash
env PYTHONPATH="$NOVA_REPO/src" python utils/find_rf_disagreements.py \
  training_labels/tae_like_train.csv \
  models/nova_mode_classifier.joblib \
  rf_vs_manual_disagreements.csv
```

Compares manually sorted labels against Random Forest predictions and outputs only modes where RF and manual labels disagree, including RF confidence (`p_good`). It is used to identify candidates for targeted label re-checking.

To list modes with large disagreements from `rf_vs_manual_disagreements.csv`:

```bash
awk -F, 'NR>1 && ($4<0.2 || $4>0.8)' rf_vs_manual_disagreements.csv
```

Saved result: `re-check_list.csv`

---

## Legacy utility

- `legacy/read_nova.py`

Reads NOVA output file and makes plots. It also has comments describing the data structure in the NOVA output file.
