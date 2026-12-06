"""Exercise the GUI without pretrained models, experiment data or CUDA."""

from dataclasses import replace
import hashlib
from io import BytesIO
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from ai_detector import demo, inference


def image_bytes(color="red", size=(12, 8), image_format="PNG", **options):
    with BytesIO() as target:
        Image.new("RGB", size, color).save(target, format=image_format, **options)
        return target.getvalue()


class ImageTests(unittest.TestCase):
    def test_validate_decoded_type_and_keep_exif_original(self):
        exif = Image.Exif()
        exif[274] = 6
        data = image_bytes(image_format="JPEG", exif=exif)
        upload = demo.validate_upload(data)
        self.assertEqual(upload.data, data)
        self.assertEqual(upload.preview.size, (8, 12))
        self.assertEqual(upload.size, (12, 8))
        self.assertEqual(upload.suffix, ".jpg")
        self.assertEqual(upload.sha256, hashlib.sha256(data).hexdigest())

    def test_reject_corruption_type_and_limits(self):
        for data in (b"corrupt", b"<svg></svg>", image_bytes(image_format="GIF"),
                     image_bytes(size=(6001, 1))):
            with self.subTest(length=len(data)), self.assertRaises(demo.DemoError):
                demo.validate_upload(data)
        with patch.object(demo, "MAX_UPLOAD_MIB", 0):
            with self.assertRaisesRegex(demo.DemoError, "no larger"):
                demo.validate_upload(image_bytes())
        with patch.object(demo, "MAX_PIXELS", 90):
            with self.assertRaisesRegex(demo.DemoError, "megapixels"):
                demo.validate_upload(image_bytes())
        with patch.object(Image, "MAX_IMAGE_PIXELS", 60):
            with self.assertRaisesRegex(demo.DemoError, "safe decompression"):
                demo.validate_upload(image_bytes())


class SessionTests(unittest.TestCase):
    def test_private_original_bytes_cleanup_and_duplicate_guard(self):
        upload = demo.validate_upload(image_bytes())
        state = demo.DemoSession(demo.AnalysisInput(upload.sha256, "cuda", 3, Path("experiment")))
        backend = Mock()
        path = None

        def execute(source, *, device, gpu_index, progress):
            nonlocal path
            path = source
            self.assertEqual(source.read_bytes(), upload.data)
            self.assertEqual(source.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual((device, gpu_index), ("cuda", 3))
            state.analyze(backend, upload, progress)
            raise inference.InferenceError("worker failure")

        backend.infer_detectors.side_effect = execute
        with self.assertRaisesRegex(inference.InferenceError, "worker failure"):
            state.analyze(backend, upload, None)
        backend.infer_detectors.assert_called_once()
        self.assertFalse(path.exists())
        self.assertTrue(state.can_analyze)
        backend.infer_detectors.side_effect = None
        state.analyze(backend, upload, None)
        state.analyze(backend, upload, None)
        self.assertFalse(backend.infer_detectors.call_args.args[0].exists())
        self.assertEqual(backend.infer_detectors.call_count, 2)

    def test_experiment_and_gpu_index_invalidate_results(self):
        key = demo.AnalysisInput("hash", "cuda", 1, Path("experiment"))
        state = demo.DemoSession(key, run=Mock(), ensembles={"svm_rbf": Mock()})
        state.select(key)
        self.assertIsNotNone(state.run)
        state.select(replace(key, experiment=Path("other")))
        self.assertIsNone(state.run)
        self.assertFalse(state.ensembles)
        state.run = Mock()
        state.select(replace(state.key, gpu_index=2))
        self.assertIsNone(state.run)


class AppTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.experiment = Path(work.name)
        artifacts = self.experiment / "ensemble_8"
        artifacts.mkdir()
        (artifacts / "protocol.json").write_text(json.dumps({
            "model_order": list(inference.DETECTOR_ORDER), "test_count": 2205,
        }))
        row = dict(accuracy=.91, balanced_accuracy=.82, macro_f1=.85, roc_auc=.94,
                   tn=1604, fp=25, fn=43, tp=533, count=2205)
        self.metrics_path = artifacts / "metrics.json"
        self.metrics_path.write_text(json.dumps({
            name: row for name in (*inference.DETECTOR_ORDER, *inference.CLASSIFIERS)
        }))
        self.detector_run = inference.DetectorRun(tuple(
            inference.DetectorPrediction(name, .75, 1, .2, "checkpoint", {}, 0, None, None)
            for name in inference.DETECTOR_ORDER
        ), 12.34, "image", "protocol", "cuda:0", 0)
        self.backend = Mock()
        self.backend.infer_detectors.side_effect = self.predict

        def classify(run, classifier):
            svm = classifier.startswith("svm_")
            return inference.EnsemblePrediction(
                classifier, .75 if svm else .35, int(svm),
                "uncalibrated sigmoid of SVM decision margin" if svm else "calibration unverified",
                1.1 if svm else None, .02, "artifact", "protocol",
            )

        self.backend.infer_ensemble.side_effect = classify
        self.enterContext(patch.object(inference, "InferenceBackend", return_value=self.backend))
        self.enterContext(patch.object(sys, "argv", ["streamlit_app.py", "--experiment-dir", str(self.experiment)]))
        self.app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py",
                                     default_timeout=10).run()
        self.assertFalse(self.app.exception)

    def predict(self, path, *, device, gpu_index, progress):
        self.assertTrue(path.is_file())
        for i, name in enumerate(inference.DETECTOR_ORDER):
            progress(inference.Progress(name, i, 8, True))
            progress(inference.Progress(name, i + 1, 8, False))
        return self.detector_run

    def upload(self, contents):
        return self.app.file_uploader[0].set_value(("demo.png", contents, "image/png")).run()

    def analyze(self):
        self.upload(image_bytes())
        return self.app.button[0].click().run()

    def test_classifiers_reuse_results_and_unrelated_widget_does_not_repeat(self):
        self.assertTrue(self.app.button[0].disabled)
        self.assertEqual(self.app.selectbox[0].value, "svm_rbf")
        self.assertEqual(self.app.radio[0].value, "cuda")
        app = self.analyze()
        self.assertFalse(app.exception)
        self.assertTrue(app.button[0].disabled)
        self.assertEqual(app.metric[0].value, "AI-generated")
        self.assertTrue(any("uncalibrated" in item.value for item in app.caption))
        self.assertEqual(len(app.dataframe[0].value), 8)
        app.selectbox[0].select("meta_mlp").run()
        self.assertEqual(app.metric[0].value, "Real")
        app.selectbox[1].select("npr").run()
        app.selectbox[0].select("svm_rbf").run()
        self.backend.infer_detectors.assert_called_once()
        self.assertEqual(self.backend.infer_ensemble.call_count, 2)

    def test_device_new_upload_and_removal_clear_results(self):
        app = self.analyze()
        app.radio[0].set_value("cpu").run()
        self.assertFalse(app.metric)
        self.backend.infer_detectors.assert_called_once()
        app.button[0].click().run()
        self.assertEqual(self.backend.infer_detectors.call_args.kwargs["device"], "cpu")
        self.upload(image_bytes("blue"))
        self.assertFalse(app.metric)
        self.assertEqual(self.backend.infer_detectors.call_count, 2)
        app.file_uploader[0].clear().run()
        self.assertTrue(app.button[0].disabled)

    def test_invalid_image_and_backend_errors_are_visible(self):
        self.upload(b"invalid")
        self.assertIn("decoded", self.app.error[0].value)
        self.assertTrue(self.app.button[0].disabled)
        self.backend.infer_detectors.assert_not_called()
        self.backend.infer_detectors.side_effect = inference.InferenceError("Selected GPU unavailable")
        app = self.analyze()
        self.assertIn("GPU unavailable", app.error[0].value)
        self.assertFalse(app.metric)
        self.assertTrue(app.session_state.wildfc_session.can_analyze)
        self.backend.infer_detectors.side_effect = self.predict
        self.backend.infer_ensemble.side_effect = inference.InferenceError("Incompatible classifier artifact")
        app.button[0].click().run()
        self.assertIn("Incompatible classifier artifact", app.error[0].value)
        self.assertEqual(len(app.dataframe[0].value), 8)
        self.assertFalse(app.metric)

    def test_benchmark_tables_confusion_and_missing_artifact(self):
        app = self.app
        self.assertTrue(any("2,205 held-out" in item.value for item in app.caption))
        self.assertEqual(len(app.dataframe[0].value), 6)
        self.assertEqual(len(app.dataframe[1].value), 8)
        self.assertEqual(app.dataframe[0].value.iloc[0]["Balanced accuracy"], .82)
        self.assertEqual(app.table[0].value.iloc[0]["Predicted Real"], 1604)
        self.metrics_path.unlink()
        app.run()
        self.assertIn("Cannot read the WildFC benchmark", app.warning[0].value)
        self.assertFalse(app.exception)
        self.backend.infer_detectors.assert_not_called()


if __name__ == "__main__":
    unittest.main()
