"""Exercise frozen DailyBench evaluation with synthetic caches and CPU estimators."""

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.svm import SVC

from ai_detector import dailybench as task1
from ai_detector import dailybench_eval as spec
from ai_detector import dailybench_predictions as prediction
from ai_detector import dailybench_stacking as stacking
from ai_detector import inference
from ai_detector.manifests import manifest_digest


RUNTIME = {"device": "cpu", "versions": {"torch": "synthetic"}}


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture_scores(rows):
    base = np.array([[.15] * 8, [.86] * 8, [.35] * 4 + [.76] * 4])
    noise = np.random.default_rng(42).uniform(-.08, .08, (len(rows), 8))
    return base[[r["multiclass_label"] for r in rows]] + noise


class FakePredictor:
    load_seconds = .01
    metadata = {"binary": True, "transform": "fixture", "score": "sigmoid", "device": "cpu"}

    def __init__(self, scores, *, stop_after=None):
        self.scores = scores
        self.seen = []
        self.stop_after = stop_after

    def __call__(self, rows):
        if self.stop_after is not None and len(self.seen) >= self.stop_after:
            raise OSError("interrupted")
        self.seen.extend(row["path"] for row in rows)
        return [self.scores[row["path"]] for row in rows]

    def resources(self):
        return {"peak_host_rss_bytes": 128}


class DailyBenchEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.run = self.root / "run"
        self.output = self.root / "iteration2"
        self.cache = self.output / "base_predictions"
        self.wildfc = self.root / "wildfc"
        self.all_rows = []
        for part, size in (("detector_train", 4), ("meta_train", 30), ("test", 10)):
            split, role, _ = task1.PARTITIONS[part]
            for i in range(size):
                source = f"{part}/{i}"
                for category, (binary, label) in task1.LABELS.items():
                    stamp = f"{source}/{category}"
                    self.all_rows.append({
                        "path": f"data/{stamp}.jpg", "sha256": sha(stamp), "pixel_sha256": sha("pixel/" + stamp),
                        "dataset": spec.DATASET, "dataset_revision": spec.REVISION, "label": binary,
                        "multiclass_label": label, "category": category, "partition": part, "split": split,
                        "training_role": role, "source_id": source, "source_sha256": sha(source),
                        "source_pixel_sha256": sha("pixel/" + source), "leakage_group": source,
                        "generator": "synthetic" if label else None,
                        "manipulation_type": "localized" if label == 2 else None,
                    })
        self.write_frozen()
        self.data = spec.frozen(self.run)
        self.scores = fixture_scores(self.data.rows)
        self.weights = {
            "schema": prediction.SCHEMA, "detector_order": list(inference.DETECTOR_ORDER),
            "reference_protocol_sha256": sha("wildfc protocol"), "reference_manifest_sha256": sha("wildfc view"),
            "reference_prediction_sha256": {name: sha(name + " prediction") for name in inference.DETECTOR_ORDER},
            "detectors": {name: {"checkpoint_sha256": sha(name),
                                "inference_signature": {"device": "cuda:0", "model": name,
                                                        "weights": {"weights": sha("weights")},
                                                        "code": {"adapter": sha("adapter")}}}
                          for name in inference.DETECTOR_ORDER},
        }
        spec.write_json(self.cache / "weights.json", self.weights)

    def write_frozen(self):
        hashes = {}
        for name, parts in task1.VIEWS.items():
            path = self.run / "splits" / name
            task1.atomic(path, b"".join(task1.encode(row) for row in self.all_rows if row["partition"] in parts))
            hashes[name] = manifest_digest(path)
        config = {"dataset": spec.DATASET, "revision": spec.REVISION, "seed": 42,
                  "inventory_sha256": sha("inventory"), "manifest_sha256": hashes}
        spec.write_json(self.run / "protocol.json", {
            **config, "scope": "custom_course_repartition_of_benchmark_evaluation_images",
            "partitions": task1.PARTITIONS, "shared_held_out_sha256": hashes["test.jsonl"],
        })
        spec.write_json(self.run / "dataset_summary.json", {
            **config, "counts": {part: {"images": sum(row["partition"] == part for row in self.all_rows)}
                                 for part in task1.PARTITIONS},
        })

    def mock_predictor(self, name, **kwargs):
        column = inference.DETECTOR_ORDER.index(name)
        return FakePredictor({r["path"]: float(p) for r, p in zip(self.data.rows, self.scores[:, column])}, **kwargs)

    def extract(self, name, predictor):
        expected = prediction.identity(self.data, self.weights, name, RUNTIME, 1 if name == "spai" else 4)
        with redirect_stdout(io.StringIO()):
            return prediction.extraction(self.data, self.weights, name, self.cache / f"{name}.json",
                                         expected, lambda: predictor)

    def complete(self):
        for name in inference.DETECTOR_ORDER:
            self.extract(name, self.mock_predictor(name))

    def test_frozen_partition_and_both_label_views(self):
        self.assertEqual(len(self.data.rows), 120)
        self.assertEqual(set(row["partition"] for row in self.data.rows), {"meta_train", "test"})
        self.assertEqual([(row["label"], row["multiclass_label"]) for row in self.data.rows[:3]],
                         [(0, 0), (1, 1), (1, 2)])
        path = self.run / "splits" / "test.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "fingerprint|SHA-256"):
            spec.frozen(self.run)

    def test_rejects_cross_partition_source_wrong_label_and_role(self):
        test = next(row for row in self.all_rows if row["partition"] == "test")
        meta = next(row for row in self.all_rows if row["partition"] == "meta_train")
        for key, bad, detail in (("source_id", meta["source_id"], "cross-partition"),
                                 ("multiclass_label", 2, "label"),
                                 ("training_role", "detector", "role")):
            previous = test[key]
            test[key] = bad
            self.write_frozen()
            with self.assertRaisesRegex(ValueError, detail):
                spec.frozen(self.run)
            test[key] = previous

    def test_checkpoints_are_verified_against_wildfc_protocol(self):
        reference = self.wildfc / "checkpoints"
        expected = self.weights["detectors"]
        for name in inference.DETECTOR_ORDER:
            path = reference / name / "finetuned.pt"
            path.parent.mkdir(parents=True)
            path.write_text(name)
        with patch.object(prediction, "InferenceBackend") as backend:
            backend.return_value._prediction_metadata.return_value = (None, expected)
            backend.return_value.protocol_sha256 = self.weights["reference_protocol_sha256"]
            backend.return_value._protocol = {"manifest_sha256": self.weights["reference_manifest_sha256"],
                                             "prediction_sha256": self.weights["reference_prediction_sha256"]}
            self.assertEqual(prediction.pin_checkpoints(self.wildfc, reference, self.cache), self.weights)
            (reference / "spai/finetuned.pt").write_text("changed checkpoint")
            with self.assertRaisesRegex(ValueError, "SPAI|spai.*checkpoint SHA-256"):
                prediction.pin_checkpoints(self.wildfc, reference, self.cache)

    def test_partial_chunk_resume_and_cache_reuse(self):
        name = "npr"
        first = self.mock_predictor(name, stop_after=prediction.CHUNK_IMAGES)
        with self.assertRaisesRegex(OSError, "interrupted"):
            self.extract(name, first)
        self.assertEqual(len(first.seen), prediction.CHUNK_IMAGES)
        with (self.cache / "npr.progress.jsonl").open("ab") as stream:
            stream.write(b'{"incomplete')
        second = self.mock_predictor(name)
        self.extract(name, second)
        self.assertEqual(first.seen + second.seen, [r["path"] for r in self.data.rows])
        cache = self.cache / "npr.json"
        original_sha = manifest_digest(cache)
        self.extract(name, None)
        self.assertEqual(original_sha, manifest_digest(cache))
        self.assertFalse((self.cache / "npr.progress.jsonl").exists())

    def test_rejects_corrupt_partial_chunk(self):
        name = "npr"
        with self.assertRaises(OSError):
            self.extract(name, self.mock_predictor(name, stop_after=prediction.CHUNK_IMAGES))
        journal = self.cache / "npr.progress.jsonl"
        head, body = journal.read_bytes().splitlines()
        chunk = json.loads(body)
        chunk["rows"][0]["score"] = .5
        journal.write_bytes(head + b"\n" + task1.encode(chunk))
        with self.assertRaisesRegex(ValueError, "Corrupt complete"):
            self.extract(name, self.mock_predictor(name))

    def test_aligned_cache_and_rejection_of_stale_or_corrupt_scores(self):
        self.complete()
        found, provenance = prediction.load_cache(self.data, self.cache)
        np.testing.assert_array_equal(found, self.scores)
        self.assertEqual(provenance["detector_order"], list(inference.DETECTOR_ORDER))
        path = self.cache / "npr.json"
        original = path.read_bytes()
        mutations = (
            (lambda value: value["results"][0].update(score=.45), False, "payload SHA-256"),
            (lambda value: value["provenance"].update(checkpoint_sha256=sha("wrong")), True, "stale"),
            (lambda value: value["results"][1].update(value["results"][0]), True, "alignment"),
            (lambda value: value["results"][0].update(score=1.5), True, "Invalid continuous"),
            (lambda value: value["results"].pop(), True, "incomplete"),
        )
        for change, reseal, error in mutations:
            with self.subTest(error=error):
                value = json.loads(original)
                change(value)
                if reseal:
                    value.pop("payload_sha256")
                    value["payload_sha256"] = prediction.fingerprint(value)
                spec.write_json(path, value)
                with self.assertRaisesRegex(ValueError, error):
                    prediction.load_cache(self.data, self.cache)
        row = dict(json.loads(original)["results"][0], score=float("nan"))
        with self.assertRaisesRegex(ValueError, "Invalid continuous"):
            prediction.validate_rows(self.data.rows, [row])
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            prediction.load_cache(self.data, self.cache)

    def test_batched_scores_and_orientation_preserve_singleton_semantics(self):
        predictor = prediction.Predictor.__new__(prediction.Predictor)
        predictor.device = "cpu"
        predictor.name = "community_forensics"
        predictor.metadata = {"binary": False}
        observed = []

        def transform(image):
            observed.append(image.size)
            self.assertEqual(image.mode, "RGB")
            return torch.tensor([.25])

        predictor.transform = transform
        predictor.model = lambda x: torch.cat((-x, x), dim=1)
        image = self.root / "oriented.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (5, 3)).save(image, exif=exif)
        row = {"path": image.name, "sha256": manifest_digest(image)}
        with patch.object(prediction, "ROOT", self.root):
            single = predictor([row])
            multi = predictor([row, row])
            predictor.name = "npr"
            predictor([row])
        self.assertEqual(observed, [(3, 5), (3, 5), (3, 5), (5, 3)])
        self.assertAlmostEqual(single[0], multi[0], places=7)
        self.assertEqual(multi[0], multi[1])
        with self.assertRaisesRegex(ValueError, "SPAI"):
            spec.batch_sizes(["spai=2"])

    def test_replay_checks_batch_drift_without_sampling_wildfc_test(self):
        name = "npr"
        training = self.data.rows[:8]
        heldout = next(row for row in self.data.rows if row["partition"] == "test")
        reference = self.wildfc / "splits/stacking_evaluation.jsonl"
        task1.atomic(reference, b"".join(map(task1.encode, [*training, heldout])))
        self.weights["reference_manifest_sha256"] = manifest_digest(reference)
        cache = self.wildfc / "base_predictions/npr.json"
        predictor = self.mock_predictor(name)
        results = [dict(row, score=predictor.scores[row["path"]]) for row in [*training, heldout]]
        spec.write_json(cache, {"results": results})
        self.weights["reference_prediction_sha256"][name] = manifest_digest(cache)
        expected = prediction.identity(self.data, self.weights, name, RUNTIME, 4)
        report = prediction.replay(name, self.data, self.weights, self.wildfc, expected, predictor, 8)
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["profiles"]), {"1", "4"})
        self.assertNotIn(heldout["path"], predictor.seen)

        with patch.object(FakePredictor, "__call__", autospec=True,
                          side_effect=lambda _, rows: [predictor.scores[r["path"]] + (.001 if len(rows) > 1 else 0)
                                                        for r in rows]):
            changed = prediction.replay(name, self.data, self.weights, self.wildfc, expected, predictor, 8)
        self.assertFalse(changed["passed"])
        self.assertTrue(changed["profiles"]["1"]["passed"])
        self.assertGreater(changed["profiles"]["4"]["max_singleton_error"], prediction.REPLAY_ATOL)

    def test_metrics_matrix_and_missing_classes(self):
        actual = np.array([0, 1, 1, 2])
        predicted = np.array([0, 0, 1, 2])
        result = stacking.metrics(actual, predicted, np.eye(3)[actual], stacking.MULTICLASS_NAMES)
        self.assertEqual(result["accuracy"], .75)
        self.assertAlmostEqual(result["balanced_accuracy"], 5 / 6)
        self.assertEqual(result["macro_ovr_auroc"], 1)
        self.assertEqual(result["macro_ovr_average_precision"], 1)
        self.assertEqual(result["confusion_matrix"]["values"], [[1, 0, 0], [1, 1, 0], [0, 0, 1]])
        tiny = stacking.metrics([0], [1], [[.4, .6]], stacking.BINARY_NAMES)
        self.assertEqual(tiny["accuracy"], 0)
        self.assertIsNone(tiny["per_class"][1]["recall"])
        self.assertIsNone(tiny["auroc"])
        self.assertIsNone(tiny["average_precision"])
        with self.assertRaisesRegex(ValueError, "requires every class"):
            list(stacking.fit_methods(self.scores[:1], np.array([0]), False))

    def test_binary_multiclass_all_estimators_serialize_and_share_cache(self):
        self.complete()
        scores, provenance = prediction.load_cache(self.data, self.cache)
        mask = np.array([row["partition"] == "meta_train" for row in self.data.rows])
        held_out = scores[~mask]
        cache_snapshot = {p.name: manifest_digest(p) for p in self.cache.glob("*.json")}
        for task in ("binary", "multiclass"):
            with self.subTest(task=task), redirect_stdout(io.StringIO()), patch.object(
                    stacking, "fit_methods", wraps=stacking.fit_methods) as fit:
                report = stacking.evaluate(task, self.data, scores, provenance, self.output, self.wildfc)
                rerun = stacking.evaluate(task, self.data, scores, provenance, self.output, self.wildfc)
                self.assertEqual(report, rerun)
                fit.assert_called_once()
                np.testing.assert_array_equal(fit.call_args.args[0], scores[mask])
                np.testing.assert_array_equal(
                    fit.call_args.args[1], [r["label" if task == "binary" else "multiclass_label"]
                                            for r in self.data.rows if r["partition"] == "meta_train"])
                for name in inference.CLASSIFIERS:
                    self.assertEqual(report["methods"][name]["count"], 30)
                    target = self.output / task
                    if name == "meta_mlp":
                        saved = torch.load(target / "meta_classifier.pt", weights_only=True)
                    else:
                        saved = joblib.load(target / f"{name}.joblib")
                    self.assertEqual(saved["class_order"], [0, 1] if task == "binary" else [0, 1, 2])
                    calls, ranking, _ = stacking.fitted_prediction(name, saved, held_out)
                    self.assertEqual(ranking.shape, (30, len(saved["class_order"])))
                    with (target / "heldout_predictions.csv").open(newline="") as stream:
                        logged = [row for row in csv.DictReader(stream) if row["method"] == name]
                    np.testing.assert_array_equal(calls, [int(row["prediction"]) for row in logged])
        binary = spec.read_json(self.output / "binary/metrics.json")
        always = binary["methods"]["always_ai"]
        self.assertAlmostEqual(always["accuracy"], 2 / 3)
        self.assertEqual(always["balanced_accuracy"], .5)
        self.assertEqual([x["rate"] for x in always["positive_detection"].values()], [1, 1])
        multiclass = spec.read_json(self.output / "multiclass/metrics.json")
        self.assertAlmostEqual(multiclass["methods"]["training_majority"]["accuracy"], 1 / 3)
        self.assertEqual(binary["held_out_sha256"], multiclass["held_out_sha256"])
        self.assertEqual(cache_snapshot, {p.name: manifest_digest(p) for p in self.cache.glob("*.json")})

    def test_existing_rbf_transfer_and_overlap_without_fitting(self):
        model = stacking.classifiers(np.array([0, 1, 1]))["svm_rbf"]
        model.fit(stacking.transform_scores(self.scores[:6]), [0, 1, 1, 0, 1, 1])
        self.assertIsInstance(model.steps[-1][1], SVC)
        path = self.wildfc / "ensemble_8/svm_rbf.joblib"
        path.parent.mkdir(parents=True)
        joblib.dump(model, path)
        row = next(r for r in self.data.rows if r["partition"] == "test")
        task1.atomic(self.wildfc / "splits/detector_train.jsonl",
                     task1.encode({**row, "split": "train", "training_role": "detector"}))
        backend = inference._Stacker("svm_rbf", model, manifest_digest(path))
        with patch.object(stacking, "InferenceBackend") as loader, patch.object(stacking, "fit_methods") as fit:
            loader.return_value.protocol_sha256 = self.weights["reference_protocol_sha256"]
            loader.return_value._load_classifier.side_effect = (
                lambda name: backend if name == "svm_rbf" else self.raise_missing(name))
            result = stacking.evaluate("transfer", self.data, self.scores, {
                "reference_protocol_sha256": self.weights["reference_protocol_sha256"],
            }, self.output, self.wildfc)
            fit.assert_not_called()
        self.assertEqual(set(result["methods"]), {"svm_rbf"})
        self.assertEqual(len(result["unavailable_methods"]), 5)
        audit = spec.read_json(self.output / "transfer_baseline/overlap.json")
        self.assertEqual(audit["wildfc_training"]["detector"]["pixel_sha256"]["dailybench_matches"]["test"],
                         [row["path"]])

    @staticmethod
    def raise_missing(name):
        raise inference.InferenceError(f"Missing {name}")


if __name__ == "__main__":
    unittest.main()
