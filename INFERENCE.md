# WildFC inference backend

Run from the repository root in the experiment's Python environment. The eight
fine-tuned checkpoints, eight cached detector predictions, evaluation manifest,
ensemble directory, and repository-local pretrained weights and upstream code
must already be present. Use an experiment directory that you control and trust.
Joblib artifacts execute Python code during deserialization. Only the expected
filenames inside that directory are eligible for loading.

## Command line

```sh
python -m ai_detector.inference /path/to/image.jpg \
  --experiment-dir reports/wildfc_demo --device cuda --gpu-index 0 \
  --classifier svm_rbf
```

The default device is `cpu`. Classifier choices are `svm_rbf` (default),
`svm_linear`, `logistic_l2`, `random_forest`, `xgboost`, and `meta_mlp`.
A successful command writes one JSON object to stdout. Progress and execution
errors go to stderr. An execution error exits with status 1.

## Python API

```python
from dataclasses import asdict
from ai_detector.inference import InferenceBackend

backend = InferenceBackend("reports/wildfc_demo")
run = backend.infer_detectors(
    "/path/to/image.jpg", device="cuda", gpu_index=0,
    progress=lambda event: print(event.detector, event.completed, event.total),
)
primary = backend.infer_ensemble(run)
alternate = backend.infer_ensemble(run, "logistic_l2")
result = {"detector_run": asdict(run), "ensemble": asdict(primary)}
```

Retain the `DetectorRun` while switching classifiers. Progress callbacks run
synchronously before and after each detector. Label 1 represents AI-generated
and label 0 represents real. SVM labels use a strictly positive decision margin.
The sigmoid of the margin is an uncalibrated score. All other labels use a score
strictly greater than 0.5. Classifier score semantics are included in the result.

Each detector runs in a fresh subprocess with two CPU threads. CUDA workers
reuse `.cache/detectors/gpu<N>_inference.lock` to coordinate with the existing
training, benchmark and reconstruction commands. Keep the cache and CUDA
device-index mapping consistent across processes using the same physical GPU.
A shared NFS cache can serialize independent hosts for the same index, and
coordination depends on the mount honoring advisory locks. The CUDA allocator
cap is the smaller of 7,500,000,000 bytes and 80% of device memory, with TF32
disabled. The cap applies to the PyTorch allocator. Per-worker peak CUDA
allocated and reserved bytes and Linux peak process RSS are reported.

Ensemble provenance includes the protocol and loaded artifact SHA-256 hashes.
The protocol binds the manifest, cached scores, and checkpoints. Detector
workers compare the current original weights and inference signature with the
cache and checkpoint metadata. The original classical bundles embed the full
protocol and require matching serialized library versions. The original MLP
file records its feature order, architecture configuration and normalization
statistics. The original protocol has no independent hashes for the ensemble
model files and the MLP file does not embed detector checkpoint hashes. Run
the regression verification to check the actual saved estimators against the
experiment outputs. Keep the experiment and pretrained cache stable while an
inference run is in progress.

## University workstation regression verification

Run this command from the repository root with the experiment's virtual environment active.

```sh
python -m ai_detector.inference --verify \
  --experiment-dir reports/wildfc_demo --device cuda --gpu-index 0 \
  > /tmp/wildfc_phase1_verification.json
```

The command checks manifest alignment, replays all six classifiers on the
cached held-out scores, then runs all eight detectors on the first reserved
stacking-training row in the manifest. It checks the image hash and compares
the eight live scores and six live ensemble outputs against their cached-score
counterparts. The JSON includes score and class mismatch counts, maximum
absolute errors, classifier and checkpoint hashes, and worker resource peaks.
A completed verification with a discrepancy writes the JSON report and exits
with status 1. Held-out predictions serve only as regression references.

| Comparison | Absolute tolerance | Class agreement |
| --- | --- | --- |
| Cached detector columns against held-out CSV | 0 | Required |
| Held-out ensemble scores | 0.000001 | Required |
| Live detector scores against cached scores | 0.0001 | Required |
| Live versus cached ensemble scores | 0.001 | Required |

The held-out CSV stores SVM sigmoids. For those rows the reference label is
derived from the stored score at the original benchmark threshold. Live versus
cached SVM labels both use raw margins. Reproduce the original CUDA setup for
the live regression. A CPU run uses the same detector adapters, and numerical
drift outside the fixed tolerances is reported.

Synthetic tests run with lightweight fixtures on CPU.

```sh
python -m unittest discover -s tests -p test_inference.py -v
```
