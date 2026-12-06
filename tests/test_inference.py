"""Inference contracts exercised on CPU without any pretrained weights."""

import contextlib
import csv
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
from PIL import Image
import sklearn
import torch
import xgboost

from ai_detector import inference as api
from ai_detector import _inference_worker as worker
from ai_detector.classical_ensemble import classifiers
from ai_detector.ensemble import DEFAULT_CONFIG, MetaClassifier, predict_meta, transform_scores
from ai_detector.inference_verification import verify
from ai_detector.manifests import manifest_digest

ORDER = (
    "fatformer", "effort_chameleon", "effort_genimage", "community_forensics",
    "spai", "npr", "npr_progan", "safe",
)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "image.png"
        Image.new("L", (3, 2)).save(self.image)
        self.rows = [
            {"path": str(self.image), "sha256": manifest_digest(self.image), "split": "train",
             "label": 0, "training_role": "stacking", "group": "real"},
            {"path": "test.png", "sha256": "a" * 64, "label": 1, "split": "test", "group": "fake"},
        ]
        self.scores = np.array([[0.5, .2, .8, .3, .7, .4, .6, .5],
                                [.9, .4, .3, .8, .1, .7, .9, .6]])
        manifest = self.root / "splits/stacking_evaluation.jsonl"
        manifest.parent.mkdir()
        manifest.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.protocol = {
            "model_order": list(ORDER), "manifest_sha256": manifest_digest(manifest),
            "prediction_sha256": {}, "detector_checkpoint_sha256": {},
            "mlp_config": DEFAULT_CONFIG, "train_count": 1, "test_count": 1,
            "sklearn_version": sklearn.__version__, "xgboost_version": xgboost.__version__,
        }
        self.signatures = {}
        for name, column in zip(ORDER, self.scores.T):
            checkpoint = self.checkpoint(name)
            checkpoint.parent.mkdir(parents=True)
            signature = {"model": name, "device": "cuda:0", "weights": {"weights": "a" * 64},
                         "code": {"adapter": "b" * 64}}
            self.signatures[name] = signature
            torch.save({"model": name, "config": {"base_signature": signature["weights"],
                        "microbatch": 1}, "updates": {"bias": torch.tensor([0.0])}}, checkpoint)
            digest = manifest_digest(checkpoint)
            self.protocol["detector_checkpoint_sha256"][name] = digest
            cache = self.root / f"base_predictions/{name}.json"
            cache.parent.mkdir(exist_ok=True)
            cache.write_text(json.dumps({
                "model": name, "checkpoint_sha256": digest, "inference_signature": signature,
                "input_manifest_sha256": self.protocol["manifest_sha256"],
                "results": [dict(row, score=float(score)) for row, score in zip(self.rows, column)],
            }))
            self.protocol["prediction_sha256"][name] = manifest_digest(cache)
        self.ensemble = self.root / "ensemble_8"
        self.ensemble.mkdir()
        self.save_protocol()
        self.backend = api.InferenceBackend(self.root)

    def checkpoint(self, name):
        return self.root / f"checkpoints/{name}/finetuned.pt"

    def save_protocol(self):
        (self.ensemble / "protocol.json").write_text(json.dumps(self.protocol))

    def dump_classifier(self, name, estimator, **fields):
        bundle = dict(estimator=estimator, model_order=list(ORDER), protocol=self.protocol,
                      feature_transform=api.FEATURE_TRANSFORM)
        joblib.dump({**bundle, **fields}, self.ensemble / f"{name}.joblib")

    def save_mlp(self, **fields):
        model = MetaClassifier(8).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.1)
        mean = np.arange(8, dtype=np.float32) / 10
        scale = np.arange(1, 9, dtype=np.float32)
        saved = dict(state_dict=model.state_dict(), mean=torch.from_numpy(mean),
                     scale=torch.from_numpy(scale), model_order=list(ORDER), config=DEFAULT_CONFIG)
        torch.save({**saved, **fields}, self.ensemble / "meta_classifier.pt")
        return model, mean, scale

    def detector(self, name, score, device="cpu"):
        return api.DetectorPrediction(
            name, float(score), int(score > 0.5), .01,
            self.protocol["detector_checkpoint_sha256"][name],
            {**self.signatures[name], "device": device}, 100, None, None,
        )

    def detector_run(self):
        return api.DetectorRun(tuple(self.detector(n, x) for n, x in zip(ORDER, self.scores[0])),
                               .1, self.rows[0]["sha256"], self.backend.protocol_sha256, "cpu", None)

    def test_score_extraction_and_ties(self):
        self.assertEqual(worker.score_logits(torch.tensor([[0.]]), True), .5)
        self.assertEqual(worker.score_logits(torch.tensor([[1., 1.]]), False), .5)
        self.assertAlmostEqual(worker.score_logits(torch.tensor([[-1.]]), True), .26894142)
        self.assertAlmostEqual(worker.score_logits(torch.tensor([[0., 2.]]), False), .88079708, places=6)
        with self.assertRaisesRegex(api.InferenceError, "Invalid detector score"):
            worker.score_logits(torch.tensor([float("nan")]), True)

    def test_svm_margin_ties_and_float_rounding(self):
        scores = np.array([[0., 1., .2, .4, .5, .6, .8, .9]] * 3)
        estimator = Mock()
        estimator.decision_function.return_value = np.array([-1e-30, 0, 1e-30])
        result = api._Stacker("svm_rbf", estimator, "hash").predict(scores)
        np.testing.assert_allclose(estimator.decision_function.call_args.args[0], transform_scores(scores))
        np.testing.assert_array_equal(result[0], [.5, .5, .5])
        np.testing.assert_array_equal(result[1], [False, False, True])
        self.assertIn("uncalibrated", result[3])

    def test_class_one_column_and_strict_threshold(self):
        estimator = Mock(classes_=np.array([1, 0]))
        estimator.predict_proba.return_value = np.array([[.5, .5], [.7, .3]])
        scores, labels, _, semantics = api._Stacker("xgboost", estimator, "hash").predict(self.scores)
        np.testing.assert_array_equal(scores, [.5, .7])
        np.testing.assert_array_equal(labels, [False, True])
        self.assertIn("calibration unverified", semantics)

    def test_mlp_restore_and_classifier_switch_use_same_detector_run(self):
        model, mean, scale = self.save_mlp()
        run = self.detector_run()
        rng = torch.get_rng_state()
        with patch.object(self.backend, "infer_detectors") as detector:
            mlp = self.backend.infer_ensemble(run, "meta_mlp")
            stacker = Mock()
            stacker.predict.return_value = (np.array([.5]), np.array([False]), [0], "margin")
            stacker.artifact_sha256 = "hash"
            with patch.object(self.backend, "_load_classifier", return_value=stacker):
                svm = self.backend.infer_ensemble(run)
            detector.assert_not_called()
        self.assertEqual(mlp.score, float(predict_meta(model, mean, scale, self.scores[:1])[0]))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual((svm.classifier, svm.prediction, svm.decision_margin), ("svm_rbf", 0, 0))

    def test_missing_corrupted_and_outside_artifacts(self):
        with self.assertRaisesRegex(api.InferenceError, "Cannot access experiment artifact"):
            self.backend.infer_ensemble(self.detector_run())
        target = self.ensemble / "svm_rbf.joblib"
        target.write_text("corrupt")
        with self.assertRaisesRegex(api.InferenceError, "Cannot load classifier"):
            self.backend.infer_ensemble(self.detector_run())
        with TemporaryDirectory() as directory:
            outside = Path(directory) / "svm_rbf.joblib"
            outside.touch()
            target.unlink()
            target.symlink_to(outside)
            with patch("joblib.load") as load:
                with self.assertRaisesRegex(api.InferenceError, "Invalid experiment artifact path"):
                    self.backend.infer_ensemble(self.detector_run())
                load.assert_not_called()
        self.save_mlp(scale=torch.zeros(8))
        with self.assertRaisesRegex(api.InferenceError, "normalization scale"):
            self.backend.infer_ensemble(self.detector_run(), "meta_mlp")

    def test_protocol_nan_roundtrip(self):
        self.protocol["parameters"] = {
            "xgboost": {"missing": float("nan")}
        }
        self.save_protocol()
        self.backend = api.InferenceBackend(self.root)

        rng = np.random.default_rng(42)
        train = transform_scores(rng.uniform(.05, .95, (24, 8)))
        labels = np.arange(len(train)) % 2
        model = classifiers(labels)["svm_rbf"]
        model.fit(train, labels)

        self.dump_classifier("svm_rbf", model)
        result = self.backend.infer_ensemble(self.detector_run())
        self.assertEqual(result.classifier, "svm_rbf")

        self.protocol["parameters"]["xgboost"]["missing"] = 0.0
        self.dump_classifier("svm_rbf", model)

        with self.assertRaisesRegex(
            api.InferenceError, "protocol or feature transform mismatch"
        ):
            self.backend.infer_ensemble(self.detector_run())

    def test_protocol_and_cache_mismatches(self):
        self.protocol["model_order"] = list(reversed(ORDER))
        self.save_protocol()
        with self.assertRaisesRegex(api.InferenceError, "detector order"):
            api.InferenceBackend(self.root)
        self.protocol["model_order"] = list(ORDER)
        self.save_protocol()
        self.dump_classifier("svm_rbf", None, protocol={})
        with self.assertRaisesRegex(api.InferenceError, "protocol or feature transform mismatch"):
            self.backend.infer_ensemble(self.detector_run())
        cache = self.root / f"base_predictions/{ORDER[0]}.json"
        cache.write_text("{}")
        with self.assertRaisesRegex(api.InferenceError, "cached predictions SHA-256"):
            self.backend.infer_detectors(self.image)

    def test_checkpoint_validation_precedes_loading(self):
        name = ORDER[0]
        _, expected = self.backend._prediction_metadata()
        with patch("torch.load") as load:
            with self.assertRaisesRegex(api.InferenceError, "checkpoint SHA-256"):
                worker.predict(name, self.checkpoint(ORDER[1]), self.image, "cpu", expected[name])
            load.assert_not_called()
        saved = torch.load(self.checkpoint(name), weights_only=True)
        saved["model"] = "wrong"
        torch.save(saved, self.checkpoint(name))
        expected[name]["checkpoint_sha256"] = manifest_digest(self.checkpoint(name))
        with self.assertRaisesRegex(api.InferenceError, "Wrong checkpoint model"):
            worker.predict(name, self.checkpoint(name), self.image, "cpu", expected[name])

    def test_weight_signature_and_spai_checks(self):
        name = "spai"
        _, expected = self.backend._prediction_metadata()
        checkpoint = self.checkpoint(name)
        saved = torch.load(checkpoint, weights_only=True)
        with patch("ai_detector.artifacts.inference_signature",
                   return_value={**self.signatures[name], "weights": {"different": "weight"}}):
            with self.assertRaisesRegex(api.InferenceError, "Original weights differ"):
                worker.predict(name, checkpoint, self.image, "cpu", expected[name])
        saved["config"]["microbatch"] = 4
        torch.save(saved, checkpoint)
        expected[name]["checkpoint_sha256"] = manifest_digest(checkpoint)
        with self.assertRaisesRegex(api.InferenceError, "microbatch-1"):
            worker.predict(name, checkpoint, self.image, "cpu", expected[name])
        saved["config"].update(microbatch=1, spai_config_sha256="c" * 64)
        torch.save(saved, checkpoint)
        expected[name]["checkpoint_sha256"] = manifest_digest(checkpoint)
        with patch.object(worker, "manifest_digest", return_value="d" * 64):
            with self.assertRaisesRegex(api.InferenceError, "SPAI configuration changed"):
                worker.predict(name, checkpoint, self.image, "cpu", expected[name])

    def test_worker_uses_exif_rgb_updates_and_eval(self):
        name = "community_forensics"
        _, expected = self.backend._prediction_metadata()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (3, 2)).save(self.image, exif=exif)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.ones(1))

            def forward(self, tensor):
                self_test.assertTrue(torch.is_inference_mode_enabled())
                self_test.assertFalse(self.training)
                return self.bias

        def transform(image):
            self.assertEqual((image.mode, image.size), ("RGB", (2, 3)))
            return torch.zeros(3, 3, 2)

        self_test = self
        with patch("ai_detector.artifacts.inference_signature",
                   return_value={**self.signatures[name], "device": "cpu"}), \
             patch("ai_detector.detectors.build_detector",
                   return_value=(Model(), transform, {"binary": True})):
            result = worker.predict(name, self.checkpoint(name), self.image, "cpu", expected[name])
        self.assertEqual((result.score, result.prediction), (.5, 0))

    def test_invalid_score_rows_and_order(self):
        for invalid in (float("inf"), float("nan"), -.1, 1.1, "0.5"):
            with self.subTest(invalid=invalid), self.assertRaises(api.InferenceError):
                api._score_matrix([[invalid] * 8])
        run = self.detector_run()
        for detectors in (run.detectors[:7], run.detectors[::-1]):
            with self.assertRaisesRegex(api.InferenceError, "all eight"):
                self.backend.infer_ensemble(replace(run, detectors=detectors))
        changed = replace(run.detectors[0], checkpoint_sha256="f" * 64)
        with self.assertRaisesRegex(api.InferenceError, "checkpoint SHA-256"):
            self.backend.infer_ensemble(replace(run, detectors=(changed, *run.detectors[1:])))

    def test_invalid_image_and_pillow_bomb_stop_before_workers(self):
        with patch.object(api, "_run_detector") as run:
            with patch.object(Image, "MAX_IMAGE_PIXELS", 4):
                with self.assertRaisesRegex(api.InferenceError, "Invalid image"):
                    self.backend.infer_detectors(self.image)
            self.image.write_text("not an image")
            with self.assertRaisesRegex(api.InferenceError, "Invalid image"):
                self.backend.infer_detectors(self.image)
            run.assert_not_called()

    def test_sequential_worker_execution_progress_lock_and_temp_cleanup(self):
        order, progress = [], []
        lock = self.root / "detectors/gpu3_inference.lock"

        def execute(command, **kwargs):
            import fcntl

            name, result = command[3], Path(command[6])
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(len(kwargs["pass_fds"]), 1)
            with lock.open("a") as stream:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            score = self.scores[0, len(order)]
            order.append(name)
            result.write_text(json.dumps(asdict(self.detector(name, score, "cuda:0"))))
            return SimpleNamespace(returncode=0)

        with patch.object(api, "CACHE", self.root), patch.object(api.subprocess, "run", side_effect=execute) as run:
            result = self.backend.infer_detectors(self.image, device="cuda", gpu_index=3,
                                                  progress=progress.append)
        self.assertEqual(tuple(order), ORDER)
        self.assertEqual(tuple(pred.name for pred in result.detectors), ORDER)
        self.assertEqual([p.completed for p in progress if not p.started], list(range(1, 9)))
        self.assertFalse(Path(run.call_args.args[0][6]).parent.exists())
        with lock.open("a") as stream:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_real_worker_subprocess_rejects_changed_checkpoint(self):
        self.checkpoint(ORDER[0]).write_bytes(b"changed")
        with self.assertRaisesRegex(api.InferenceError,
                                    r"(?s)fatformer worker.*checkpoint SHA-256 differs"):
            self.backend.infer_detectors(self.image)

    def test_failed_worker_stops_and_cleans_up(self):
        def fail(command, **kwargs):
            kwargs["stdout"].write(b"synthetic failure")
            return SimpleNamespace(returncode=9)

        with patch.object(api.subprocess, "run", side_effect=fail) as process:
            with self.assertRaisesRegex(api.InferenceError, "fatformer.*synthetic failure"):
                self.backend.infer_detectors(self.image)
        process.assert_called_once()
        self.assertFalse(Path(process.call_args.args[0][6]).parent.exists())

    def test_cli_arguments_and_json(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            for options in ([], ["--verify", "image"], ["image", "--gpu-index", "-1"],
                            ["image", "--classifier", "unknown"]):
                with self.assertRaises(SystemExit) as error:
                    api.main(options)
                self.assertEqual(error.exception.code, 2)
        stdout = io.StringIO()
        self.save_mlp()
        with patch.object(api, "_run_detector", side_effect=self.synthetic_worker), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = api.main([str(self.image), "--experiment-dir", str(self.root),
                             "--classifier", "meta_mlp", "--device", "cpu"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["ensemble"]["classifier"], "meta_mlp")
        self.assertIn("[1/8] fatformer", stderr.getvalue())

    def synthetic_worker(self, name, checkpoint, expected, image, device, gpu_index, work):
        return self.detector(name, self.scores[0, ORDER.index(name)], device)

    def test_verification_replays_all_six_saved_estimators_and_reports_drift(self):
        rng = np.random.default_rng(42)
        train = transform_scores(rng.uniform(.05, .95, (24, 8)))
        labels = np.arange(len(train)) % 2
        test_row = self.rows[1]
        heldout = {"path": test_row["path"], "sha256": test_row["sha256"],
                   "source": test_row["group"], "label": test_row["label"]}
        heldout.update(zip(ORDER, self.scores[1]))
        features = transform_scores(self.scores[1:])
        from scipy.special import expit

        for name, model in classifiers(labels).items():
            model.fit(train, labels)
            self.dump_classifier(name, model)
            value = expit(model.decision_function(features))[0] if name.startswith("svm_") else model.predict_proba(features)[0, 1]
            heldout[name] = float(value)
        model, mean, scale = self.save_mlp()
        heldout["meta_mlp"] = float(predict_meta(model, mean, scale, self.scores[1:])[0])
        path = self.ensemble / "heldout_predictions.csv"

        def write_csv():
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(heldout))
                writer.writeheader()
                writer.writerow(heldout)

        write_csv()
        with patch.object(api, "_run_detector", side_effect=self.synthetic_worker):
            report = verify(self.backend, device="cpu", gpu_index=0)
            self.assertTrue(report["passed"])
            self.assertEqual(tuple(report["heldout_ensemble"]), api.CLASSIFIERS)
            heldout["svm_rbf"] = 0 if heldout["svm_rbf"] > .5 else 1
            write_csv()
            report = verify(self.backend, device="cpu", gpu_index=0)
        self.assertFalse(report["passed"])
        self.assertEqual(report["heldout_ensemble"]["svm_rbf"]["class_mismatches"], 1)


if __name__ == "__main__":
    unittest.main()
