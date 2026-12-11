"""Scheduler integration without detector weights or CUDA."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from ai_detector import inference as api
import test_dailybench_live as dailybench


class FakeChild:
    def __init__(self, delay, status):
        self.pid = 10
        self.delay = delay
        self.status = status
        self.returncode = None
        self.killed = self.reaped = False

    def poll(self):
        if self.returncode is None:
            self.delay -= 1
            if self.delay <= 0:
                self.returncode = self.status
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self):
        self.reaped = True
        return self.returncode


class ConcurrentTests(unittest.TestCase):
    def setUp(self):
        self.fixture = dailybench.LiveTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.backend = self.fixture.backend("binary")
        self.image = self.fixture.fixture.root / "input.png"
        self.image.write_bytes(dailybench.image_bytes())
        self.children, self.directories = [], []
        self.peak = 0
        self.failure = False
        self.available = 32 * 1024**2
        self.rss = 128
        self.enterContext(patch.object(api, "CACHE", self.fixture.fixture.root))
        self.enterContext(patch.object(api, "sleep"))
        self.enterContext(patch.object(api, "_memory_kib", side_effect=
                                    lambda path, key: self.available if key == "MemAvailable:" else self.rss))
        self.real_popen = subprocess.Popen
        self.start = self.enterContext(patch.object(api.subprocess, "Popen", side_effect=self.launch))

    def launch(self, command, **kwargs):
        name = command[3]
        index = api.DETECTOR_ORDER.index(name)
        directory = Path(command[6]).parent
        self.directories.append(directory)
        expected = json.loads((directory / "expected.json").read_text())
        score = .1 * index
        self.assertEqual(Path(kwargs["stdout"].name), directory / "worker.log")
        self.assertEqual(len(kwargs["pass_fds"]), 2)
        self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "2")
        self.assertIn("--concurrent", command)
        signature = {**expected["inference_signature"], "device": "cuda:0"}
        result = api.DetectorPrediction(name, score, int(score > .5), .01,
                                        expected["checkpoint_sha256"], signature, 100, 20, 30)
        (directory / "result.json").write_text(json.dumps(asdict(result)))
        if self.failure:
            kwargs["stdout"].write(b"synthetic failure")
        child = FakeChild(10 if index == 0 else 1, 9 if self.failure and index == 1 else 0)
        self.children.append(child)
        self.peak = max(self.peak, sum(item.returncode is None for item in self.children))
        return child

    def infer(self, progress=None):
        return self.backend.infer_detectors(self.image, device="cuda", workers=2, progress=progress)

    def test_bounded_ordered_and_isolated(self):
        events = []
        run = self.infer(events.append)
        self.assertEqual(self.peak, 2)
        self.assertEqual(len(set(self.directories)), 8)
        self.assertEqual([result.name for result in run.detectors], list(api.DETECTOR_ORDER))
        finished = [event for event in events if not event.started]
        self.assertEqual(finished[0].detector, api.DETECTOR_ORDER[1])
        self.assertEqual([event.completed for event in finished], list(range(1, 9)))
        self.assertEqual(run.sampled_aggregate_rss_bytes, 2 * self.rss * 1024)
        self.assertTrue(all(not folder.exists() for folder in self.directories))

    def test_worker_failure_cancels_peer(self):
        self.failure = True
        with self.assertRaisesRegex(api.InferenceError, "synthetic failure"):
            self.infer()
        self.assertEqual(len(self.children), 2)
        self.assertTrue(self.children[0].killed and self.children[0].reaped)

    def test_interrupt_and_memory_abort(self):
        with patch.object(api, "sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.infer()
        self.assertTrue(any(child.killed and child.reaped for child in self.children))
        self.rss = api.RSS_LIMIT_KIB + 1
        with self.assertRaisesRegex(api.InferenceError, "memory budget"):
            self.infer()
        self.available = 19 * 1024**2
        self.start.reset_mock()
        with self.assertRaisesRegex(api.InferenceError, "20 GiB"):
            self.infer()
        self.start.assert_not_called()

    def test_worker_rejects_missing_supervisor_before_loading(self):
        with patch.object(subprocess, "Popen", self.real_popen):
            process = subprocess.run(
                [sys.executable, "-m", "ai_detector._inference_worker", "safe", "missing", "missing", "missing",
                 "cpu", "--parent-pid", "0"], capture_output=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn(b"supervisor has already exited", process.stderr)


if __name__ == "__main__":
    unittest.main()
