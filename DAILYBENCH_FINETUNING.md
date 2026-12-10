# DailyBench Tasks 3 and 4 evaluation workflow

Apply the Task 3 patch to project commit
`fec59150110fc5b4e6d3544a61bb82a45493a2db`. Run from the repository root on
`karp` or `joshi` with the existing virtual environment and cached model
sources. This workflow uses the eight WildFC-fine-tuned checkpoints under
`reports/wildfc_demo/checkpoints/`. It verifies them against the completed
WildFC protocol before continuing training. Keep `reports/wildfc_demo/`
and `reports/dailybench/experiment/iteration2/` available for reproducibility.

All new production artifacts are under
`reports/dailybench/experiment/iterations_3_4/`. The authoritative input is
the existing DailyBench detector-training view. The protocol verifies every
frozen view, source boundary, label and hash, then trains on the 7,680
detector-training rows in the full experiment. The loader verifies each
image's file hash when reading it. The evaluation cache uses the unchanged
1,920 meta-training and 2,400 held-out rows. Counts come from the validated
manifest. Real images have binary label zero, and both generated and edited
images have binary label one. Meta-training and test image pixels are first
read at the post-training prediction stage.

## Environment and checkpoint verification

```bash
git rev-parse HEAD
.venv/bin/python -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); print([(torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())])'
.venv/bin/python -m ai_detector.dailybench validate --run experiment
.venv/bin/python -m ai_detector.dailybench_finetune verify
```

Run the verification once for the shared output. It verifies the exact
WildFC checkpoint digests, parameter-delta metadata, original pretrained
hashes and inference signature. The Task 2 reference manifest, prediction
files and ensemble protocol must be present. Verification and training use
offline mode. Workstation verification requires the existing local
pretrained files. Training workers independently check the parent being
used. They apply its updates before freezing recipe-specific parameters or
creating a fresh optimizer.

The underlying training transforms, parameter groups, losses, learning-rate
formulas, effective batch sizes and mixed-precision policy come from the
WildFC implementation. The worker uses the recorded WildFC microbatch and
the original accumulation calculation. FatFormer retains its float32
wavelet loss path, and SPAI retains the primary microbatch of one. Each epoch
uses a seeded shuffle without replacement over the detector-training
manifest. This preserves the 2:1 binary class ratio and uses every row once.
It replaces WildFC's inverse-frequency replacement sampling for Community
Forensics and SAFE. Learning-rate formulas use the same successful-update
index and the complete 20-epoch DailyBench update count from the start.

## Throughput and concurrency benchmark

Run paired benchmarks on the same host, with the same models, limits, and
number of optimizer windows. The example uses one complete window per
detector to limit setup time. Increase `--windows` for a steadier estimate.
A window means the full original gradient-accumulation sequence, so one
FatFormer window can involve 256 images. The benchmark performs real
optimizer steps on detector-training images in an isolated process and
persists measurements only. Production training always starts from the
verified WildFC parent or the existing DailyBench recovery state.

```bash
.venv/bin/python -u -m ai_detector.dailybench_finetune benchmark \
  --profile karp-serial --gpu-index 0 --jobs 1 --windows 1 \
  --detectors fatformer npr
.venv/bin/python -u -m ai_detector.dailybench_finetune benchmark \
  --profile karp-pair --gpu-index 0 --jobs 2 --windows 1 \
  --detectors fatformer npr
```

Repeat on `joshi` with distinct profiles such as `joshi-serial` and
`joshi-pair`, and repeat for the other intended groups. The host-specific
benchmark directories contain `summary.json` and a status file per detector.

```bash
.venv/bin/python -c 'import json, pathlib; root=pathlib.Path("reports/dailybench/experiment/iterations_3_4/benchmarks"); [print(path, json.loads(path.read_text())["aggregate_images_per_second"]) for path in sorted(root.glob("*/*/summary.json"))]'
```

Per-detector measurements include images per second, peak RSS, peak CUDA
allocator use, and estimated scoring time for one and 20 training epochs.
The aggregate rate divides total training examples by concurrent makespan,
including worker setup. Compare it with the serial rate for the same job
set. Total wall time also depends on periodic checkpoint writes, NFS
contention, model warm-up, and which detectors run together. A short
benchmark can miss memory peaks from checkpointing or later input sizes.

Defaults reserve 7,152 MiB of CUDA allocator memory and 8,192 MiB of host RSS
per worker, with separate aggregate caps of 24,576 MiB each. Adjust
`--gpu-mib`, `--gpu-total-mib`, `--host-mib`, and `--host-total-mib` after
measuring. The launcher checks that each requested slot fits the combined
limits. CUDA uses per-process allocator caps and leaves at least ten percent
of visible device memory unreserved by this job. CUDA context and external
allocations are outside the allocator cap. Host RSS is sampled and can
miss transient peaks. The launcher stops an over-budget worker at the
next signal delivery. An existing user-level cgroup can add a hard host cap
when desired, provided it leaves space for every requested worker.

CPU limits default to `--threads 2 --cpu-total 4`; `--jobs 2` fits that budget.
One supervisor per host coordinates its workers and takes that GPU's Task 2
lock. Supervisors on different hosts share the old cache-wide lock so that
legacy training or inference taking the exclusive lock can still coordinate.
Per-detector locks in the shared DailyBench run also prevent two hosts from
training the same detector. Run from the same NFS-backed checkout and
cache paths, with working `flock` semantics and consistent GPU index mapping.

## One-epoch proof of concept

For sequential execution, use `--jobs 1`. To use both hosts, start the
following commands in separate tmux sessions on the indicated machines.
Use `--jobs 2` only for a group whose benchmark supports it.

```bash
# karp
.venv/bin/python -u -m ai_detector.dailybench_finetune train \
  --gpu-index 0 --jobs 2 --stop-after 1 \
  --detectors fatformer effort_chameleon npr safe

# joshi
.venv/bin/python -u -m ai_detector.dailybench_finetune train \
  --gpu-index 0 --jobs 2 --stop-after 1 \
  --detectors spai effort_genimage community_forensics npr_progan
```

There is one uninterrupted 20-epoch schedule. The proof-of-concept command
stops at the first epoch boundary. It writes the epoch-1 delta and a
`last.pt` checkpoint containing the complete state, with the next position
at epoch 2. Reading both hosts' statuses requires no GPU.

```bash
.venv/bin/python -m ai_detector.dailybench_finetune status
```

Workers print newline-delimited JSON for current epoch and batch, latest
loss, elapsed time, ETA, memory, checkpoint and resumption events. Per-model
`status.json` and `history.json` hold the latest state and epoch metrics.
An abruptly killed worker can leave an older status. The saved checkpoint
determines the resume position.

## Resume through epoch 20

Repeat the training commands against the same output with `--stop-after 20`
(or omit that option). The first epoch counts toward the 20. Stop and
resource settings can change without changing the training schedule.

```bash
# karp
.venv/bin/python -u -m ai_detector.dailybench_finetune train \
  --gpu-index 0 --jobs 2 --stop-after 20 \
  --detectors fatformer effort_chameleon npr safe

# joshi
.venv/bin/python -u -m ai_detector.dailybench_finetune train \
  --gpu-index 0 --jobs 2 --stop-after 20 \
  --detectors spai effort_genimage community_forensics npr_progan
```

On an interruption or CUDA OOM, wait for the failed invocation to exit and
run the same command with fewer jobs. To recover an individual detector
sequentially, for example SPAI:

```bash
.venv/bin/python -u -m ai_detector.dailybench_finetune train \
  --gpu-index 0 --jobs 1 --stop-after 20 --detectors spai
```

If a model needs a larger allocator budget even in isolation, increase the
per-job budget deliberately after checking the device's capacity. The
launcher never adjusts microbatch size, effective batch size, or learning
rate to recover from OOM. If the required recipe cannot fit, the run
remains incomplete. Model and optimizer updates within an uncommitted
window are discarded. `last.pt` is atomically replaced at completed
optimizer windows (every 20 by default, configurable with
`--save-every`) and at every epoch boundary. It contains optimizer,
mixed-precision scaler, schedule state, progress, history and RNG
state. Any skipped prefix in an interrupted epoch is replayed through
CPU transforms to recover their position. Changing CUDA kernels or Python
library implementations can change floating-point results or augmentation
behavior. CPU equivalence tests do not establish bitwise CUDA reproducibility.

Each completed epoch retains an inference-compatible delta snapshot. Only the
latest checkpoint retains the full optimizer state. Allow storage for 20
deltas, one full training state, and one temporary write per detector.
Deltas can be large for detectors with many trainable parameters. Inspect
the epoch-1 disk usage before continuing. The finalized checkpoint shares
storage with the epoch-20 snapshot using an NFS hard link. Treat both names
as immutable. The final seal binds the training protocol, epoch history
and checkpoint hashes.

## Validate final checkpoints and score the frozen evaluation view

After all eight complete, run validation once. It verifies the parent set,
Task 1 fingerprints, every final checkpoint payload, 20 epoch records, and
the stored hashes. The new `base_predictions/lineage.json` registry binds the
checkpoint set to the original WildFC ancestry. It is separate from the
Task 2 `weights.json` registry and cache.

```bash
.venv/bin/python -m ai_detector.dailybench_finetune status
.venv/bin/python -m ai_detector.dailybench_finetune validate-final
```

Run all detectors from one workstation, or use these disjoint subsets on the
two hosts. The existing bulk inference code preserves original image
preprocessing and score conventions. Inference uses one loaded detector
per worker and singleton batches. Repeat the same command to resume safely.
The inference process retains the verified Task 2 allocator cap.

```bash
# karp
.venv/bin/python -u -m ai_detector.dailybench_finetune predict \
  --gpu-index 0 --detectors fatformer effort_chameleon npr safe

# joshi
.venv/bin/python -u -m ai_detector.dailybench_finetune predict \
  --gpu-index 0 --detectors spai effort_genimage community_forensics npr_progan
```

Finally, validate once and fit both meta-classifier sets using the same new
scores. These commands run on CPU. Iteration 3 is binary and Iteration 4
is multiclass. They retain Task 2's model settings, metrics, subgroup
conventions, and predetermined RBF SVM primary classifier.

```bash
.venv/bin/python -m ai_detector.dailybench_finetune validate-cache
.venv/bin/python -m ai_detector.dailybench_finetune binary
.venv/bin/python -m ai_detector.dailybench_finetune multiclass
```

Reports appear under `iterations_3_4/iteration3/binary/` and
`iterations_3_4/iteration4/multiclass/`. They include the existing report
formats and frozen held-out predictions. Task 2 scoring, validation and
classifier modules retain their original byte fingerprints.
