"""Sequential live inference and read-only cached replay for DailyBench."""

from dataclasses import dataclass
import csv
import hashlib
import io
from pathlib import Path
from time import perf_counter

from .config import ROOT
from .dailybench_eval import DEFAULT_RUN, frozen
from .dailybench_lineage import scoring_inputs, training_input
from .inference import (
    CLASSIFIERS, DETECTOR_ORDER, FEATURE_TRANSFORM, InferenceBackend, InferenceError,
    _artifact, _read_json, _require,
)
from .manifests import manifest_digest

DEFAULT_OUTPUT = DEFAULT_RUN / "iterations_3_4"
LABELS = {"binary": ("Real", "AI involved"),
          "multiclass": ("Real", "Fully AI-generated", "AI-augmented")}
REPORTS = {"binary": "iteration3/binary", "multiclass": "iteration4/multiclass"}


@dataclass(frozen=True)
class LiveResult:
    prediction: int
    scores: tuple
    score_semantics: str
    seconds: float


class DailyBenchLive(InferenceBackend):
    """Reuse the verified single-image worker with DailyBench checkpoint metadata."""

    def __init__(self, output=DEFAULT_OUTPUT, run_dir=DEFAULT_RUN, mode="multiclass"):
        self.root = Path(output).resolve()
        self.mode = mode
        try:
            _require(mode in LABELS, "Unknown DailyBench classification mode")
            directory = Path(run_dir).resolve()
            self.data = training_input(directory, frozen(directory))
            self.frozen, self.registry = scoring_inputs(self.root, self.data)
            self.protocol_sha256 = self.frozen.lineage_sha256
            self._protocol = {"detector_checkpoint_sha256": {
                name: self.registry["detectors"][name]["checkpoint_sha256"] for name in DETECTOR_ORDER}}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise InferenceError(f"Cannot verify finalized DailyBench lineage in {self.root}: {exc}") from exc

    def _prediction_metadata(self):
        return None, self.registry["detectors"]

    def report_protocol(self):
        from . import dailybench_stacking

        protocol = _read_json(_artifact(self.root, f"{REPORTS[self.mode]}/protocol.json"))
        inputs = protocol["inputs"]
        for key, value in self.frozen.provenance.items():
            _require(inputs.get(key) == value, f"DailyBench evaluation protocol differs on {key}")
        _require(inputs["task"] == self.mode and inputs["detector_order"] == list(DETECTOR_ORDER)
                 and inputs["feature_transform"] == FEATURE_TRANSFORM
                 and inputs["implementation_sha256"] == manifest_digest(Path(dailybench_stacking.__file__)),
                 "DailyBench evaluation mode, feature order, or implementation differs")
        _require(all(inputs["detectors"][name]["checkpoint_sha256"]
                     == self._protocol["detector_checkpoint_sha256"][name] for name in DETECTOR_ORDER),
                 "DailyBench evaluation checkpoint set differs")
        return protocol

    def checked_artifact(self, protocol, filename):
        path = _artifact(self.root, f"{REPORTS[self.mode]}/{filename}")
        content = path.read_bytes()
        _require(hashlib.sha256(content).hexdigest() == protocol["artifact_sha256"].get(filename),
                 f"DailyBench artifact SHA-256 mismatch: {path}")
        return content

    def infer_ensemble(self, run, classifier):
        import joblib
        import numpy as np
        import sklearn
        from sklearn.exceptions import InconsistentVersionWarning
        from threadpoolctl import threadpool_limits
        import warnings
        from .dailybench_stacking import fitted_prediction

        start = perf_counter()
        try:
            _require(classifier in CLASSIFIERS, "Unknown DailyBench classifier")
            features = self._run_scores(run)
            protocol = self.report_protocol()
            versions = protocol["inputs"]["versions"]
            filename = "meta_classifier.pt" if classifier == "meta_mlp" else f"{classifier}.joblib"
            content = self.checked_artifact(protocol, filename)
            if classifier == "meta_mlp":
                import torch
                _require(str(torch.__version__) == versions["torch"], "DailyBench PyTorch version differs")
                saved = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
            else:
                _require(sklearn.__version__ == versions["sklearn"], "DailyBench scikit-learn version differs")
                if classifier == "xgboost":
                    import xgboost
                    _require(xgboost.__version__ == versions["xgboost"], "DailyBench XGBoost version differs")
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    saved = joblib.load(io.BytesIO(content))
                self._validate_estimator_type(classifier, saved["estimator"])
                _require(saved["estimator"].n_features_in_ == len(DETECTOR_ORDER), "Wrong feature count")
            classes = list(range(len(LABELS[self.mode])))
            _require(saved["class_order"] == classes and saved["partition"] == "meta_train"
                     and saved["training_manifest_sha256"] == self.frozen.manifest_sha256,
                     "DailyBench classifier training partition, manifest or class order differs")
            with threadpool_limits(limits=2):
                predicted, ranking, semantics = fitted_prediction(classifier, saved, features)
            _require(predicted.shape == (1,) and predicted[0] in classes
                     and ranking.shape == (1, len(classes)) and np.isfinite(ranking).all(),
                     "Invalid DailyBench classifier result")
            return LiveResult(int(predicted[0]), tuple(map(float, ranking[0])), semantics, perf_counter() - start)
        except Exception as exc:
            raise InferenceError(f"Cannot evaluate DailyBench {self.mode} classifier {classifier}: {exc}") from exc

    def benchmark(self):
        import json
        from .dailybench_stacking import BINARY_NAMES, MULTICLASS_NAMES
        try:
            protocol = self.report_protocol()
            report = json.loads(self.checked_artifact(protocol, "metrics.json"))
            _require(report["task"] == self.mode and report["held_out_sha256"] == self.frozen.test_sha256,
                     "DailyBench metrics belong to a different mode or test split")
            count = protocol["inputs"]["held_out_count"]
            names = BINARY_NAMES if self.mode == "binary" else MULTICLASS_NAMES
            _require(type(count) is int and count > 0, "Invalid DailyBench held-out count")
            for name in CLASSIFIERS:
                record = report["methods"][name]
                matrix = record["confusion_matrix"]
                values = matrix["values"]
                _require(record["count"] == count and matrix["rows"] == "actual"
                         and matrix["columns"] == "predicted" and matrix["class_order"] == list(names)
                         and len(values) == len(names) and all(len(row) == len(names) for row in values)
                         and all(type(n) is int and n >= 0 for row in values for n in row)
                         and sum(map(sum, values)) == count, f"Invalid DailyBench confusion matrix for {name}")
            return count, report["methods"]
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise InferenceError(f"Cannot read DailyBench {self.mode} benchmark: {exc}") from exc


def compare_workers(backends, chosen, args, detector_atol, ensemble_atol):
    """Alternate pass order without dropping any workstation filesystem caches."""
    import numpy as np
    from .inference import CUDA_CAP_BYTES, RSS_LIMIT_KIB

    reference = backends["binary"]
    reports = []
    for index, (_, row) in enumerate(chosen):
        path = ROOT / row["path"]
        timings, runs, ensembles = {}, {}, {}
        order = (1, 2) if index % 2 == 0 else (2, 1)
        for position, workers in enumerate(order):
            start = perf_counter()
            run = reference.infer_detectors(path, device=args.device, gpu_index=args.gpu_index,
                                            workers=workers)
            _require(run.image_sha256 == row["sha256"], f"Live image hash mismatch: {path}")
            predictions = {mode: backend.infer_ensemble(run, args.classifier)
                           for mode, backend in backends.items()}
            runs[workers] = run
            ensembles[workers] = predictions
            timings[workers] = {
                "pass_order": position + 1, "end_to_end_seconds": perf_counter() - start,
                "detector_seconds": run.seconds,
                "detectors": {item.name: {
                    "seconds": item.seconds, "peak_host_rss_bytes": item.peak_host_rss_bytes,
                    "peak_cuda_allocated_bytes": item.peak_cuda_allocated_bytes,
                    "peak_cuda_reserved_bytes": item.peak_cuda_reserved_bytes,
                } for item in run.detectors},
                "sampled_aggregate_worker_rss_bytes": run.sampled_aggregate_rss_bytes,
                "sequential_peak_worker_rss_bytes": max(item.peak_host_rss_bytes for item in run.detectors)
                if workers == 1 else None,
                "worker_rss_budget_bytes": 2 * RSS_LIMIT_KIB * 1024 if workers == 2 else None,
                "allocator_upper_bound_bytes": workers * CUDA_CAP_BYTES if args.device == "cuda" else None,
                "ensemble_predictions": {mode: result.prediction for mode, result in predictions.items()},
            }
        first, second = (reference._run_scores(runs[n])[0] for n in (1, 2))
        errors = np.abs(first - second)
        scores_passed = bool((errors <= detector_atol).all() and ((first > .5) == (second > .5)).all())
        modes = {}
        for mode in backends:
            a, b = (ensembles[n][mode] for n in (1, 2))
            error = max(abs(x - y) for x, y in zip(a.scores, b.scores, strict=True))
            modes[mode] = {"max_abs_error": error, "passed": a.prediction == b.prediction and error <= ensemble_atol}
        reports.append({"path": row["path"], "runs": timings,
                        "speedup": timings[1]["end_to_end_seconds"] / timings[2]["end_to_end_seconds"],
                        "detector_abs_errors": dict(zip(DETECTOR_ORDER, errors.tolist(), strict=True)),
                        "ensemble_comparison": modes,
                        "passed": scores_passed and all(result["passed"] for result in modes.values())})
    return reports


def main():
    import argparse
    import json
    import numpy as np
    from .dailybench_lineage import load_cache
    from .inference_verification import LIVE_DETECTOR_ATOL, LIVE_ENSEMBLE_ATOL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--count", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--classifier", choices=CLASSIFIERS, default="svm_rbf")
    parser.add_argument("--compare-workers", action="store_true",
                        help="Benchmark one and two workers on the same fixed images")
    args = parser.parse_args()
    try:
        backends = {mode: DailyBenchLive(args.output, args.run_dir, mode) for mode in LABELS}
        binary = backends["binary"]
        frozen_data = binary.frozen
        if not args.compare_workers:
            frozen_data, cache, _ = load_cache(binary.root, binary.data)
        heldout = [(i, row) for i, row in enumerate(frozen_data.rows) if row["partition"] == "test"]
        chosen = sorted(heldout, key=lambda item: item[1]["sha256"])[:args.count]
        if args.compare_workers:
            results = compare_workers(backends, chosen, args, LIVE_DETECTOR_ATOL, LIVE_ENSEMBLE_ATOL)
            print(json.dumps(results, indent=2, allow_nan=False))
            return int(not results or any(not record["passed"] for record in results))
        reports = {}
        for mode, backend in backends.items():
            data = backend.checked_artifact(backend.report_protocol(), "heldout_predictions.csv")
            reports[mode] = {row["path"]: row for row in csv.DictReader(io.StringIO(data.decode()))
                             if row["method"] == args.classifier}
        results = []
        for i, row in chosen:
            path = ROOT / row["path"]
            _require(manifest_digest(path) == row["sha256"], f"Test image bytes changed: {path}")
            run = binary.infer_detectors(path, device=args.device, gpu_index=args.gpu_index)
            _require(run.image_sha256 == row["sha256"], f"Live image hash mismatch: {path}")
            scores = binary._run_scores(run)[0]
            errors = np.abs(scores - cache[i])
            modes = {}
            for mode, backend in backends.items():
                saved = reports[mode][row["path"]]
                _require(saved["sha256"] == row["sha256"], "Saved held-out row is misaligned")
                result = backend.infer_ensemble(run, args.classifier)
                expected = [float(saved[f"class_{j}_score"]) for j in range(len(LABELS[mode]))]
                error = max(abs(a - b) for a, b in zip(result.scores, expected, strict=True))
                modes[mode] = {"prediction": result.prediction, "cached_prediction": int(saved["prediction"]),
                               "max_abs_error": error, "passed": error <= LIVE_ENSEMBLE_ATOL
                               and result.prediction == int(saved["prediction"])}
            passed = (bool((errors <= LIVE_DETECTOR_ATOL).all()) and bool(((scores > .5) == (cache[i] > .5)).all())
                      and all(value["passed"] for value in modes.values()))
            results.append({"path": row["path"], "passed": passed, "detector_abs_errors":
                            dict(zip(DETECTOR_ORDER, errors.tolist(), strict=True)), "classifiers": modes})
        print(json.dumps(results, indent=2, allow_nan=False))
        return int(not results or any(not record["passed"] for record in results))
    except (InferenceError, OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"DailyBench replay failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
