# DailyBench Task 2

## Inputs and outputs

Apply Task 1 to `def01baa323edb7d9815f270450e2676189dd2a7` first. Its patch
SHA-256 is `ce984001cee0768340a7050298c7e300571159c67a675cfe68f4eea27b5c7d92`.
Run commands from the repository root in the existing environment. The default
DailyBench inputs are the validated Task 1 manifests in
`reports/dailybench/experiment` at revision
`e1ed6c1bf5b28ccb020eb76a04d923cd80685bd7`.

The reference is `reports/wildfc_demo`. Its original `ensemble_8/protocol.json`,
`splits/stacking_evaluation.jsonl`, `base_predictions/<detector>.json` and eight
`checkpoints/<detector>/finetuned.pt` files establish checkpoint provenance.
Keep the same locally installed original model sources, pinned revision
markers, pretrained initialization and Python dependencies used for WildFC.
The reference's saved classifier files and matching serialization libraries
are also required for transfer evaluation. Use trusted local model artifacts.

Task 2 processes only the reserved meta-training and held-out test rows in
`stacking_evaluation.jsonl` in this order of feature columns:

```text
fatformer effort_chameleon effort_genimage community_forensics spai npr npr_progan safe
```

It uses Task 1's binary `label` and three-class `multiclass_label`. The same
ordered score matrix and held-out manifest are shared across all experiments.
No resampling or held-out hyperparameter tuning is used. Task 2 results use
the custom DailyBench course split and include any count deviations in the
actual counts served by the fixed manifest. Training and evaluation always
use the original natural class distribution of each frozen partition.

`--run-dir`, `--wildfc`, `--checkpoint-dir`, `--predictions`, and `--output`
are global options and precede the subcommand. Alternative checkpoints must
match the pinned reference protocol used for that run. The evaluation functions
accept a validated score matrix and provenance and can reuse a separate cache
and output directory for a later checkpoint experiment. Task 2 pins the
WildFC reference and performs no detector training.

## 1. Verify Task 1 and checkpoint identities

```bash
python -m ai_detector.dailybench validate --run experiment
python -m ai_detector.dailybench_eval verify-dataset
python -m ai_detector.dailybench_eval checkpoints
```

The first command validates the images and the frozen Task 1 protocol.
`verify-dataset` rechecks every manifest fingerprint, role, view, label mapping
and source boundary, and prints the actual meta-training and held-out counts.
The last command hashes the reference artifacts and checkpoints, and writes a
DailyBench `base_predictions/weights.json` registry. It rejects a replacement
checkpoint even if its architecture is the same. Each prediction worker then
also verifies the original pretrained weights and adapter signature and loads
the fine-tuned parameters with the existing architecture checks.

## 2. Real-image smoke run

If the 15-image Task 1 smoke run is available, use it independently of the
full run. It has six score-extraction observations per detector. Batch size
one is the default for this and every other run.

```bash
python -m ai_detector.dailybench validate --run smoke
python -m ai_detector.dailybench_eval --run-dir reports/dailybench/smoke checkpoints
systemd-run --user --scope -p MemoryMax=8G \
  python -m ai_detector.dailybench_eval --run-dir reports/dailybench/smoke predict --gpu-index 0
python -m ai_detector.dailybench_eval --run-dir reports/dailybench/smoke validate-cache
python -m ai_detector.dailybench_eval --run-dir reports/dailybench/smoke binary
python -m ai_detector.dailybench_eval --run-dir reports/dailybench/smoke multiclass
```

Treat the three training and three test observations as integration checks.
The outputs sit under `reports/dailybench/smoke/iteration2`. If the user
systemd manager is unavailable, use the existing lab procedure for launching
an 8 GiB user scope.

## 3. Replay and measure throughput

The optional benchmark loads each requested detector once. It times a warm
singleton run and, when requested, one batched run on a seed-42 sample of
reserved **WildFC meta-training** rows. Both passes must agree with the
original cached scores to absolute tolerance `1e-4`, including decision-class
agreement. Batched scores must also agree with the live singleton scores.
A requested batch above one requires this matching replay to pass before
extraction. This is a numerical smoke test, and per-image floating-point
equivalence across GPU kernels and software versions is empirical.

For example, benchmark singleton extraction for all detectors with the full
DailyBench manifest present. This command reads no DailyBench images.

```bash
systemd-run --user --scope -p MemoryMax=8G \
  python -m ai_detector.dailybench_eval benchmark --gpu-index 0 --rows 24
```

To compare batch 4 with singleton inference for particular detectors in the
same pass, use these arguments on that benchmark command. Run this instead of
the preceding command if these are the settings you want to measure.

```bash
systemd-run --user --scope -p MemoryMax=8G \
  python -m ai_detector.dailybench_eval benchmark --gpu-index 0 --rows 24 \
    --batch npr=4 --batch npr_progan=4
```

See `iteration2/benchmark/<detector>.json` for measured images/s, CUDA and host
memory peaks, model-load time, replay deviations, and
`estimated_scoring_seconds`. The estimate multiplies measured scoring time
per image by the actual DailyBench stacking/evaluation manifest count. Sum
those estimates for a serial run. For a two-host run, sum each host's
assigned detectors and use the larger total as the scoring time estimate.
Add checkpoint and source verification, cold model initialization, NFS
contention, and chunk writes. Different image sizes can affect the estimate,
particularly for SPAI. The target workload is 4,320 images per detector
and 34,560 total detector-image evaluations.

## 4. Extract and resume

On one workstation, either run the following in an 8 GiB user scope or prefix
it with your normal detached launcher.

```bash
systemd-run --user --scope -p MemoryMax=8G \
  python -m ai_detector.dailybench_eval predict --gpu-index 0
```

To split work across the shared NFS checkout, run `checkpoints` once, then
start the following commands from the repository root and active environment
on the indicated hosts. Log files stay under the ignored results directory.

```bash
# karp
mkdir -p reports/dailybench/experiment/iteration2
nohup systemd-run --user --scope -p MemoryMax=8G \
  "$(command -v python)" -m ai_detector.dailybench_eval predict --gpu-index 0 \
  --detectors fatformer effort_chameleon npr safe \
  > reports/dailybench/experiment/iteration2/karp.log 2>&1 &

# joshi
mkdir -p reports/dailybench/experiment/iteration2
nohup systemd-run --user --scope -p MemoryMax=8G \
  "$(command -v python)" -m ai_detector.dailybench_eval predict --gpu-index 0 \
  --detectors effort_genimage community_forensics spai npr_progan \
  > reports/dailybench/experiment/iteration2/joshi.log 2>&1 &
```

Use the same `--batch DETECTOR=N` arguments here if you elected to benchmark
and use those batch sizes. Keep the runtime packages and GPU type consistent
across hosts. For an interrupted run, repeat the same command with the same
device, inputs and batch sizes. Multiple processes can share a cache with
disjoint detector assignments on NFS that honors advisory locks. A detector
holds its cache lock until its worker exits. Each GPU worker also takes a
host-specific GPU lock and a shared lock on the existing repository GPU lock.
Legacy jobs take that same lock exclusively and will wait for the DailyBench
workers. Avoid simultaneous writes to the checkpoint and source trees.

Each detector runs in a fresh process and stays loaded throughout its own
workload. Each completed chunk of at most 32 scores is flushed to an aligned,
checksummed journal. Only an incomplete trailing line is discarded on resume.
A fresh load repeats checkpoint verification. The final JSON is fully
validated on reuse and published atomically. A changed runtime, model,
checkpoint, manifest, inference code, or batch configuration triggers an
error. Preserve an incompatible cache and use a separate directory. A failed
image leaves an actionable error and an intact scored prefix.

The workers use CPU thread limits of two, Torch inference mode, original
transforms and score conventions, no autocast and no TF32. The CUDA allocator
cap is the smaller of 7,500,000,000 bytes and 80% of device capacity, as in the
verified inference backend. Host and CUDA peaks are recorded separately.
Community Forensics retains EXIF orientation handling. SPAI uses one
original-resolution image per batch and its original internal patch batching.
Its memory use depends on image dimensions. FatFormer and the two Effort
adapters can incur substantial startup cost from their original weights and
fine-tuned parameters. If a larger batch exceeds resource limits, use
singleton inference and a clean cache for the affected detector instead of
changing preprocessing or allocator limits. An OOM at size one needs
workstation diagnosis before proceeding. Matching benchmark replay cannot
guarantee that every full-size DailyBench image fits.

## 5. Validate, evaluate and report

Run these independent commands after both hosts finish. They reuse the same
completed detector JSON files, require no GPU, and do no detector inference.

```bash
python -m ai_detector.dailybench_eval validate-cache
python -m ai_detector.dailybench_eval transfer
python -m ai_detector.dailybench_eval binary
python -m ai_detector.dailybench_eval multiclass
```

`validate-cache` verifies the eight result fingerprints, checkpoint provenance,
feature order, continuous score range and observation alignment. The transfer
experiment uses the existing serialized scaler and stacker. RBF SVM is
required and missing or incompatible secondary models are reported separately.
The transfer folder includes an exact-file and decoded-pixel audit against the
available WildFC detector-training and stacking-training manifests. No
matching observations are silently removed. This audit does not establish
independence from WildFC near-duplicates or any upstream training corpus.

The primary classifier is fixed as RBF SVM. All fitted models use clipped
log-odds features. Normalization and weighting depend only on the reserved
meta-training observations.

| Family | Binary configuration retained from WildFC | Multiclass adaptation |
| --- | --- | --- |
| L2 logistic | StandardScaler, lbfgs, balanced weight | Native multinomial loss |
| Linear SVM | StandardScaler, LinearSVC, balanced weight | Native one-versus-rest margins |
| RBF SVM | StandardScaler, SVC, balanced weight | Native one-versus-one classification with OVR-shaped decision scores |
| Random forest | 500 trees, balanced weight | Native multiclass class scores |
| XGBoost | 300 trees, binary logistic, train-only positive weight | `multi:softprob`, multinomial log loss, train-only inverse-frequency sample weights |
| MLP | 16/8 hidden units, weighted binary BCE, 100 epochs | Three logits with weighted cross-entropy and softmax class scores |

Binary SVM calls use margin > 0 and other binary calls use score > 0.5.
Ranking uses class-specific margins or model scores. Calibration is unverified.
Macro OVR AUROC and AP average over defined class rankings, with the
denominator reported as `rankable_classes`. Unavailable metrics are JSON null.
The binary output includes the eight individual detectors, strict majority
and family votes, mean detector score, always-AI and training-majority
baselines. It reports positive detection rates for generated and augmented
images separately. The multiclass majority comes from meta-training, with
ties resolved by the fixed class order. Generator and manipulation subgroups
always include support counts, with scoring suppressed below 20. Binary
and multiclass accuracies measure different tasks.

Each completed experiment publishes a directory under
`reports/dailybench/experiment/iteration2` with `metrics.json`, `metrics.csv`,
`heldout_predictions.csv`, `confusion_primary.png` and `protocol.json`.
The last file records fitted parameters, versions, exact inputs, detector
timing and output fingerprints. Binary and multiclass folders also contain
the six fitted models. The transfer folder is `transfer_baseline`. To locate
the report-ready CSVs and figures after running any experiment:

```bash
find reports/dailybench/experiment/iteration2 -maxdepth 2 \
  \( -name metrics.csv -o -name confusion_primary.png -o -name overlap.json \) -print
```

The CPU tests exercise the workflow using synthetic inputs.

```bash
python -m unittest discover -s tests -p test_dailybench_evaluation.py -v
python -m unittest discover -s tests -v
```
