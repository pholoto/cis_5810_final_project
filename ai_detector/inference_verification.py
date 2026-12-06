"""Compare saved and live WildFC inference with the existing benchmark outputs."""

import csv
from time import perf_counter

from .config import ROOT
from .inference import CLASSIFIERS, DETECTOR_ORDER, InferenceError, _artifact, _require
from .manifests import manifest_digest

HELDOUT_ATOL = 1e-6
LIVE_DETECTOR_ATOL = 1e-4
LIVE_ENSEMBLE_ATOL = 1e-3


def _comparison(actual, expected, atol, predictions=None, reference_classes=None):
    import numpy as np

    actual, expected = np.asarray(actual), np.asarray(expected)
    _require(actual.shape == expected.shape and np.isfinite(expected).all()
             and ((0 <= expected) & (expected <= 1)).all(), "Invalid reference scores")
    differences = np.abs(actual - expected)
    expected_classes = expected > 0.5 if reference_classes is None else reference_classes
    actual_classes = actual > 0.5 if predictions is None else predictions
    class_errors = actual_classes != expected_classes
    failing = np.flatnonzero((differences > atol) | class_errors)
    return {
        "passed": not len(failing),
        "max_abs_error": float(differences.max()),
        "score_mismatches": int((differences > atol).sum()),
        "class_mismatches": int(class_errors.sum()),
        "first_mismatches": [
            {"index": int(i), "actual": float(actual[i]), "expected": float(expected[i]),
             "actual_class": int(actual_classes[i]), "expected_class": int(expected_classes[i])}
            for i in failing[:10]
        ],
    }


def verify(backend, *, device, gpu_index, progress=None):
    """Check each stacker on the held-out CSV and the first reserved training image."""
    import numpy as np
    from .ensemble import load_features

    start = perf_counter()
    try:
        manifest, _ = backend._prediction_metadata()
        rows, scores = load_features(manifest, backend.root / "base_predictions", DETECTOR_ORDER)
        train_indices = [i for i, r in enumerate(rows)
                         if r["split"] == "train" and r.get("training_role") == "stacking"]
        test_indices = [i for i, r in enumerate(rows) if r["split"] == "test"]
        counts = backend._protocol
        _require(len(train_indices) == counts.get("train_count") and train_indices
                 and len(test_indices) == counts.get("test_count") and test_indices
                 and len(train_indices) + len(test_indices) == len(rows),
                 "Evaluation manifest split counts differ from ensemble protocol")

        path = _artifact(backend.root, "ensemble_8/heldout_predictions.csv")
        with path.open(newline="", encoding="utf-8") as stream:
            heldout = list(csv.DictReader(stream))
        _require(len(heldout) == len(test_indices), "Held-out CSV row count differs from manifest")
        for entry, index in zip(heldout, test_indices):
            row = rows[index]
            _require((entry["path"], entry["sha256"], entry["source"], int(entry["label"]))
                     == (row["path"], row["sha256"], row["group"], row["label"]),
                     f"Held-out CSV is misaligned at manifest row {index + 1}")

        comparisons = {}
        for column, name in enumerate(DETECTOR_ORDER):
            comparisons[name] = _comparison(scores[test_indices, column],
                                            [float(row[name]) for row in heldout], 0)

        stackers = {name: backend._load_classifier(name) for name in CLASSIFIERS}
        heldout_ensemble = {}
        for name, stacker in stackers.items():
            values, predictions, _, _ = stacker.predict(scores[test_indices])
            report = _comparison(values, [float(row[name]) for row in heldout],
                                 HELDOUT_ATOL, predictions)
            for mismatch in report["first_mismatches"]:
                mismatch["path"] = heldout[mismatch["index"]]["path"]
            heldout_ensemble[name] = report

        index = train_indices[0]
        row = rows[index]
        image = ROOT / row["path"]
        _require(manifest_digest(image) == row["sha256"],
                 "Reserved manifest image SHA-256 differs from the manifest")
        live = backend.infer_detectors(image, device=device, gpu_index=gpu_index,
                                       progress=progress)
        _require(live.image_sha256 == row["sha256"],
                 "Live image SHA-256 differs from the reserved manifest row")
        live_scores = backend._run_scores(live)
        cached_scores = scores[index:index + 1]
        live_detectors = {}
        for column, result in enumerate(live.detectors):
            live_detectors[result.name] = {
                **_comparison(live_scores[:, column], cached_scores[:, column],
                              LIVE_DETECTOR_ATOL, np.array([result.prediction])),
                "live_score": result.score,
                "cached_score": float(cached_scores[0, column]),
                "seconds": result.seconds,
                "checkpoint_sha256": result.checkpoint_sha256,
                "peak_host_rss_bytes": result.peak_host_rss_bytes,
                "peak_cuda_allocated_bytes": result.peak_cuda_allocated_bytes,
                "peak_cuda_reserved_bytes": result.peak_cuda_reserved_bytes,
            }

        live_ensemble = {}
        for name, stacker in stackers.items():
            actual, actual_classes, _, _ = stacker.predict(live_scores)
            expected, expected_classes, _, _ = stacker.predict(cached_scores)
            # SVM classes come from raw margins, even when sigmoid rounds to 0.5.
            report = _comparison(actual, expected, LIVE_ENSEMBLE_ATOL,
                                 actual_classes, expected_classes)
            live_ensemble[name] = {
                **report, "live_score": float(actual[0]), "cached_score": float(expected[0]),
                "artifact_sha256": stacker.artifact_sha256,
            }

        return {
            "passed": all(report["passed"] for group in (
                comparisons, heldout_ensemble, live_detectors, live_ensemble
            ) for report in group.values()),
            "tolerances": {"heldout_absolute": HELDOUT_ATOL, "live_detector_absolute": LIVE_DETECTOR_ATOL,
                           "live_ensemble_absolute": LIVE_ENSEMBLE_ATOL},
            "protocol_sha256": backend.protocol_sha256,
            "manifest_sha256": counts["manifest_sha256"],
            "heldout_rows": len(test_indices),
            "heldout_detector_columns": comparisons,
            "heldout_ensemble": heldout_ensemble,
            "image": row["path"],
            "image_sha256": live.image_sha256,
            "device": live.device,
            "gpu_index": live.gpu_index,
            "live_detectors": live_detectors,
            "live_ensemble": live_ensemble,
            "seconds": perf_counter() - start,
        }
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise InferenceError(f"Workstation verification failed: {exc}") from exc
