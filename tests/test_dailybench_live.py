"""CPU artifacts and mocked isolated workers for the live DailyBench demo."""

from contextlib import redirect_stdout
import fcntl
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from ai_detector import dailybench_live as live, inference
from ai_detector.dailybench_stacking import evaluate
from ai_detector.manifests import manifest_digest
import test_dailybench_finetune as continuation
from test_streamlit_demo import image_bytes


class LiveTests(unittest.TestCase):
    def setUp(self):
        fixture = continuation.ContinuationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.registry = fixture.score_registry()

    def backend(self, mode):
        return live.DailyBenchLive(self.fixture.output, self.fixture.fixture.run, mode)

    def detector_run(self):
        backend = self.backend("binary")
        order = inference.DETECTOR_ORDER
        scores = self.fixture.fixture.scores[-1]
        return inference.DetectorRun(tuple(
            inference.DetectorPrediction(name, float(score), int(score > .5), .01,
                                         backend._protocol["detector_checkpoint_sha256"][name], {}, 0, None, None)
            for name, score in zip(order, scores, strict=True)
        ), .08, "image", backend.protocol_sha256, "cpu", None)

    def make_reports(self):
        from ai_detector.dailybench_lineage import scoring_inputs
        data, weights = scoring_inputs(self.fixture.output, self.fixture.data)
        provenance = {**data.provenance, "detector_order": list(inference.DETECTOR_ORDER),
                      "detectors": weights["detectors"]}
        reports = {}
        with redirect_stdout(io.StringIO()):
            for mode, folder in live.REPORTS.items():
                reports[mode] = evaluate(mode, data, self.fixture.fixture.scores, provenance,
                                         self.fixture.output / Path(folder).parent, self.fixture.fixture.wildfc)
        return reports

    def test_worker_paths_and_order(self):
        backend = self.backend("binary")
        worked = []

        def worker(name, checkpoint, expected, image, device, gpu, work):
            index = inference.DETECTOR_ORDER.index(name)
            self.assertEqual(checkpoint, self.fixture.output / "checkpoints" / name / "finetuned.pt")
            self.assertEqual(expected["checkpoint_sha256"], manifest_digest(checkpoint))
            worked.append(name)
            score = .2 + index / 10
            return inference.DetectorPrediction(name, score, int(score > .5), .01,
                                               expected["checkpoint_sha256"],
                                               {**expected["inference_signature"], "device": device},
                                               0, None, None)

        image = self.fixture.root / "sample.png"
        image.write_bytes(image_bytes())
        with patch.object(inference, "_run_detector", side_effect=worker):
            run = backend.infer_detectors(image, device="cpu")
        self.assertEqual(worked, list(inference.DETECTOR_ORDER))
        np.testing.assert_allclose(backend._run_scores(run)[0], [.2 + i / 10 for i in range(8)])

    def test_real_stackers_match_saved_semantics_and_reject_tampering(self):
        from ai_detector.dailybench_stacking import fitted_prediction
        import joblib

        reports = self.make_reports()
        run = self.detector_run()
        for mode in live.LABELS:
            backend = self.backend(mode)
            folder = self.fixture.output / live.REPORTS[mode]
            classifier = "svm_rbf"
            saved = joblib.load(folder / f"{classifier}.joblib")
            labels, raw, semantics = fitted_prediction(classifier, saved, backend._run_scores(run))
            result = backend.infer_ensemble(run, classifier)
            self.assertEqual(result.prediction, labels[0])
            np.testing.assert_array_equal(result.scores, raw[0])
            self.assertIn("decision", semantics)
            count, methods = backend.benchmark()
            self.assertEqual(count, 30)
            self.assertEqual(methods[classifier], reports[mode]["methods"][classifier])
            with (folder / f"{classifier}.joblib").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(inference.InferenceError, "SHA-256"):
                backend.infer_ensemble(run, classifier)

    def test_missing_lineage_or_final_checkpoints_fail(self):
        backend = self.backend("binary")
        target = self.fixture.output / "checkpoints/safe/finetuned.pt"
        target.unlink()
        image = self.fixture.root / "sample.png"
        image.write_bytes(image_bytes())
        with patch.object(inference, "_run_detector") as worker:
            with self.assertRaisesRegex(inference.InferenceError, "safe"):
                backend.infer_detectors(image)
            worker.assert_not_called()
        (self.fixture.output / "base_predictions/lineage.json").unlink()
        with self.assertRaisesRegex(inference.InferenceError, "lineage"):
            self.backend("binary")

    def test_gpu_lock_is_read_write_without_append_or_truncation(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(inference, "CACHE", Path(folder)):
            path = Path(folder) / "detectors/gpu0_inference.lock"
            path.parent.mkdir()
            path.write_text("existing")
            with inference._gpu_lock("cuda:0", 0) as (fd,):
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                self.assertEqual(flags & os.O_ACCMODE, os.O_RDWR)
                self.assertFalse(flags & os.O_APPEND)
            self.assertEqual(path.read_text(), "existing")

    def test_streamlit_defaults_and_reuses_one_detector_run_across_modes(self):
        reports = self.make_reports()
        run = self.detector_run()
        args = ["streamlit_app.py", "--dailybench-run-dir", str(self.fixture.fixture.run),
                "--dailybench-output", str(self.fixture.output)]
        with patch.object(sys, "argv", args), patch.object(live.DailyBenchLive, "infer_detectors",
                                                            return_value=run) as predict:
            app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.get("button_group")[0].value, "multiclass")
            self.assertEqual(app.selectbox[0].value, "svm_rbf")
            self.assertEqual(app.selectbox[1].value, "svm_rbf")
            self.assertEqual(len(app.selectbox[1].options), 7)
            self.assertEqual(app.radio[1].value, 1)
            app.radio[1].set_value(2).run()
            self.assertEqual([len(frame.value) for frame in app.dataframe if "Method" in frame.value], [6, 1])
            app.file_uploader[0].set_value(("demo.png", image_bytes(), "image/png")).run()
            app.button[0].click().run()
            self.assertIn(app.metric[0].value, live.LABELS["multiclass"])
            self.assertEqual(len(app.table[-1].value), 3)
            app.get("button_group")[0].set_value("binary").run()
            self.assertIn(app.metric[0].value, live.LABELS["binary"])
            self.assertEqual(len(app.table[-1].value), 2)
            self.assertEqual(len(app.selectbox[1].options), 19)
            self.assertEqual([len(frame.value) for frame in app.dataframe if "Method" in frame.value], [6, 8, 5])
            app.selectbox[1].select("safe").run()
            np.testing.assert_array_equal(app.table[-1].value.iloc[:, 1:].to_numpy(),
                                          reports["binary"]["methods"]["safe"]["confusion_matrix"]["values"])
            app.selectbox[0].select("meta_mlp").run()
            self.assertEqual(app.selectbox[1].value, "safe")
            app.get("button_group")[0].set_value("multiclass").run()
            self.assertIn(app.metric[0].value, live.LABELS["multiclass"])
            app.selectbox[1].select("xgboost").run()
            np.testing.assert_array_equal(app.table[-1].value.iloc[:, 1:].to_numpy(),
                                          reports["multiclass"]["methods"]["xgboost"]["confusion_matrix"]["values"])
            self.assertEqual(app.selectbox[0].value, "meta_mlp")
            self.assertFalse(app.exception)
            predict.assert_called_once()
            self.assertEqual(predict.call_args.kwargs["workers"], 2)


if __name__ == "__main__":
    unittest.main()
