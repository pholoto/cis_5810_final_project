"""CPU-only continuation and lineage tests with synthetic images and scores."""

from contextlib import redirect_stdout
import fcntl
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ai_detector import dailybench_finetune as cli
from ai_detector import dailybench_lineage as lineage
from ai_detector import dailybench_predictions as task2
from ai_detector import dailybench_stacking as stacking
from ai_detector import dailybench_training as training
from ai_detector.dailybench_eval import read_json, write_json
from ai_detector.inference import DETECTOR_ORDER
from ai_detector.manifests import manifest_digest
import test_dailybench_evaluation as fixtures


class ToyDataset:
    def __init__(self):
        self.noise = torch.rand(7)

    def __len__(self):
        return 7

    def __getitem__(self, index):
        return torch.tensor([(index - 3) / 5 + self.noise[index] * .1]), index % 2


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.DailyBenchEvaluationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.output = self.root / "continuation"
        self.data = lineage.training_input(self.fixture.run, self.fixture.data)
        self.config = {
            "model": "community_forensics", "epochs": 20, "updates_per_epoch": 2,
            "batches_per_epoch": 4, "microbatch": 2, "accumulation": 2,
            "lr": .02, "warmup_fraction": .2, "precision": "torch.float32", "seed": 42,
        }

    def small_train(self, place, *, stop=20, fail=None, benchmark=0):
        torch.manual_seed(77)
        model = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=self.config["lr"])
        at = 0

        def loss(model, x, y, name, config):
            nonlocal at
            at += 1
            if fail and at == 4:
                raise fail
            return torch.nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y.float())

        with redirect_stdout(io.StringIO()):
            return training.train_loop(model, opt, list(model.state_dict()), self.config, place, "cpu",
                                       lambda epoch: ToyDataset(), stop_after=stop, save_every=1,
                                       benchmark_windows=benchmark, loss_fn=loss)

    def assert_same(self, a, b):
        self.assertEqual((a["epoch"], a["next_batch"], a["steps"], a["scheduler"]),
                         (b["epoch"], b["next_batch"], b["steps"], b["scheduler"]))
        for key in a["updates"]:
            self.assertTrue(torch.equal(a["updates"][key], b["updates"][key]), key)
        for key in a["optimizer"]["state"]:
            for field, tensor in a["optimizer"]["state"][key].items():
                self.assertTrue(torch.equal(tensor, b["optimizer"]["state"][key][field]), field)
        self.assertEqual([item["loss"] for item in a["history"]], [item["loss"] for item in b["history"]])
        self.assertEqual(a["rng"]["python"], b["rng"]["python"])
        self.assertTrue(torch.equal(a["rng"]["torch"], b["rng"]["torch"]))
        self.assertTrue(torch.equal(a["rng"]["numpy"][1], b["rng"]["numpy"][1]))

    def test_warm_start_applies_parent_update_before_optimizer(self):
        model = torch.nn.Linear(1, 1)
        old = {"updates": {"bias": torch.tensor([9.])}}
        adamw = torch.optim.AdamW

        def inspect(params, **kwargs):
            self.assertTrue(torch.equal(model.bias, old["updates"]["bias"]))
            return adamw(params, **kwargs)

        with patch.object(training, "build_detector", return_value=(model, None, None)), \
             patch.object(training, "trainable_model"), patch.object(
                 training, "parameter_groups", return_value=list(model.parameters())), \
             patch.object(torch.optim, "AdamW", side_effect=inspect):
            found, opt, keys = training.initialize("community_forensics", old,
                                                    {"seed": 42, "lr": .1, "weight_decay": .01}, "cpu")
        self.assertIs(found, model)
        self.assertEqual(keys, ["bias", "weight"])
        self.assertFalse(opt.state)

    def test_parent_requires_verified_wildfc_checkpoint(self):
        name = "npr"
        path = self.root / "parent.pt"
        expected = {"model": name, "device": "cpu", "weights": {"released": fixtures.sha("released")}}
        saved = {"model": name, "format": "wildfc_trainable_delta_v1", "epoch": 20,
                 "next_batch": 0, "steps": 20, "config": {"base_signature": expected["weights"], "epochs": 20}}
        torch.save(saved, path)
        reference = {"checkpoint_sha256": manifest_digest(path), "inference_signature": expected}
        with patch.object(training, "inference_signature", return_value=expected):
            self.assertEqual(training.parent_checkpoint(path, name, reference, "cpu"), (saved, expected))
            torch.save(dict(saved, epoch=1), path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                training.parent_checkpoint(path, name, reference, "cpu")
            reference["checkpoint_sha256"] = manifest_digest(path)
            with self.assertRaisesRegex(ValueError, "complete WildFC"):
                training.parent_checkpoint(path, name, reference, "cpu")

    def test_exact_frozen_detector_rows_and_binary_mapping(self):
        self.assertEqual(len(self.data.rows), 12)
        self.assertTrue(all(row["partition"] == "detector_train" for row in self.data.rows))
        self.assertEqual([(row["label"], row["multiclass_label"]) for row in self.data.rows[:3]],
                         [(0, 0), (1, 1), (1, 2)])
        row = next(r for r in self.fixture.all_rows if r["partition"] == "detector_train")
        path = self.fixture.run / "splits/detector_train.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            lineage.training_input(self.fixture.run, self.fixture.data)
        row["label"] = 1
        self.fixture.write_frozen()
        from ai_detector.dailybench_eval import frozen
        with self.assertRaisesRegex(ValueError, "label"):
            frozen(self.fixture.run)

    def test_epoch_one_stop_keeps_schedule_and_final_state_equal(self):
        paused, direct = self.root / "paused", self.root / "direct"
        self.assertEqual(self.small_train(paused, stop=1)["epochs_completed"], 1)
        saved = torch.load(paused / "last.pt", weights_only=True)
        self.assertEqual((saved["epoch"], saved["next_batch"], saved["scheduler"]["total_updates"]), (1, 0, 40))
        self.assertAlmostEqual(saved["scheduler"]["lr"][0], .02 * 2 / 8)
        self.assertTrue((paused / "epoch-01.pt").is_file())
        self.assertFalse((paused / "finetuned.pt").exists())
        result = self.small_train(paused)
        self.small_train(direct)
        self.assertEqual(result["epochs_completed"], 20)
        self.assertEqual(len(list(paused.glob("epoch-*.pt"))), 20)
        self.assert_same(torch.load(paused / "last.pt", weights_only=True),
                         torch.load(direct / "last.pt", weights_only=True))
        write_json(paused / "protocol.json", self.config)
        training.publish_final(paused, self.config, result)
        self.assertEqual(read_json(paused / "complete.json")["checkpoint_sha256"],
                         manifest_digest(paused / "finetuned.pt"))
        self.assertEqual(torch.load(paused / "finetuned.pt", weights_only=True)["epoch"], 20)

    def test_interruptions_and_oom_recover_same_optimizer_and_model(self):
        direct = self.root / "direct"
        self.small_train(direct)
        expected = torch.load(direct / "last.pt", weights_only=True)
        for error in (InterruptedError("terminal closed"), torch.cuda.OutOfMemoryError("synthetic oom")):
            with self.subTest(error=type(error).__name__):
                folder = self.root / type(error).__name__
                with self.assertRaises(type(error)):
                    self.small_train(folder, fail=error)
                partial = torch.load(folder / "last.pt", weights_only=True)
                self.assertEqual((partial["epoch"], partial["next_batch"], partial["steps"]), (0, 2, 1))
                self.assertFalse((folder / "finetuned.pt").exists())
                self.small_train(folder)
                self.assert_same(torch.load(folder / "last.pt", weights_only=True), expected)

    def test_rejects_changed_schedule_and_disappeared_state(self):
        path = self.root / "state"
        self.small_train(path, stop=1)
        self.config["lr"] = .03
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.small_train(path)
        (path / "last.pt").unlink()
        with self.assertRaisesRegex(ValueError, "restore the training state"):
            self.small_train(path)

    def test_benchmark_is_separate_and_returns_estimate(self):
        path = self.root / "bench"
        result = self.small_train(path, benchmark=1)
        self.assertEqual(result["images"], 4)
        self.assertEqual(result["optimizer_windows"], 1)
        self.assertAlmostEqual(result["estimated_20_epochs_seconds"], 20 * result["estimated_epoch_seconds"])
        self.assertFalse((path / "last.pt").exists())

    def test_state_publication_preserves_previous_file_on_write_failure(self):
        path = self.root / "last.pt"
        training.atomic_checkpoint(path, {"step": 5})
        original = path.read_bytes()

        def broken(value, stream):
            stream.write(b"partial")
            raise OSError("NFS full")

        with patch.object(torch, "save", side_effect=broken), self.assertRaisesRegex(OSError, "NFS full"):
            training.atomic_checkpoint(path, {"step": 10})
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(path.with_name(".last.pt.tmp").exists())

    def test_host_reservations_coexist_only_across_hosts_and_exclude_legacy_writer(self):
        args = SimpleNamespace(jobs=2, gpu_index=0, gpu_mib=7000, gpu_total_mib=12000, host_mib=8000,
                               host_total_mib=24000, threads=1, cpu_total=4, stop_after=1, save_every=20, windows=1)
        with self.assertRaisesRegex(ValueError, "GPU MiB"):
            cli.validate_limits(args)
        with patch.object(cli, "CACHE", self.root), patch.object(task2, "CACHE", self.root), \
             patch("socket.gethostname", return_value="karp"):
            with cli.supervisor_lock(0) as fds:
                self.assertEqual(len(fds), 3)
                with self.assertRaisesRegex(ValueError, "busy"):
                    with cli.supervisor_lock(0):
                        self.fail("duplicate supervisor")
                with self.assertRaisesRegex(ValueError, "holds"):
                    with task2.gpu_lock(0):
                        self.fail("Task 2 should wait or fail on this host")
                with (self.root / "detectors/gpu0_inference.lock").open("a") as lock, \
                     self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch("socket.gethostname", return_value="joshi"), cli.supervisor_lock(0):
                    pass

    def score_registry(self):
        parents = self.fixture.weights
        write_json(self.output / "parents/weights.json", parents)
        for name in DETECTOR_ORDER:
            parent = parents["detectors"][name]
            signature = {**parent["inference_signature"], "device": "cpu"}
            config = {**self.config, "model": name, "input_manifest_sha256": self.data.manifest_sha256,
                      "dataset_provenance": self.data.frozen.provenance, "training_rows": len(self.data.rows),
                      "wildfc_checkpoint_sha256": parent["checkpoint_sha256"],
                      "wildfc_protocol_sha256": parents["reference_protocol_sha256"],
                      "inference_signature": signature, "base_signature": signature["weights"],
                      "runtime": fixtures.RUNTIME}
            directory = self.output / "checkpoints" / name
            write_json(directory / "protocol.json", config)
            training.atomic_checkpoint(directory / "epoch-20.pt", {
                "model": name, "format": training.FORMAT, "epoch": 20, "next_batch": 0, "steps": 40,
                "config": config, "updates": {"parameter": torch.tensor(1.)},
            })
            history = [{"epoch": i, "examples": len(self.data.rows), "successful_updates": 2 * i}
                       for i in range(1, 21)]
            training.publish_final(directory, config, {"epochs_completed": 20, "steps": 40, "history": history})
        return lineage.registry(self.output, self.data, publish=True)

    def test_lineage_rejects_wrong_training_protocol_or_changed_checkpoint(self):
        registry = self.score_registry()
        self.assertEqual(len(registry["detectors"]), 8)
        config_path = self.output / "checkpoints/npr/protocol.json"
        config = read_json(config_path)
        write_json(config_path, dict(config, input_manifest_sha256=fixtures.sha("other")))
        with self.assertRaisesRegex(ValueError, "lineage mismatch"):
            lineage.registry(self.output, self.data)
        write_json(config_path, config)
        with (self.output / "checkpoints/npr/finetuned.pt").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint SHA-256"):
            lineage.registry(self.output, self.data, publish=True)

    def test_new_predictions_reuse_both_evaluations_and_preserve_task2_cache(self):
        self.fixture.complete()
        old_hashes = {p.name: manifest_digest(p) for p in self.fixture.cache.glob("*.json")}
        self.score_registry()
        with redirect_stdout(io.StringIO()), patch.object(lineage, "runtime_metadata", return_value=fixtures.RUNTIME), \
             patch.object(lineage, "Predictor", side_effect=lambda name, *args: self.fixture.mock_predictor(name)) as load:
            for name in DETECTOR_ORDER:
                lineage.predict(self.output, self.data, name, "cpu")
                lineage.predict(self.output, self.data, name, "cpu")
            self.assertEqual(load.call_count, 8)
        adapted, scores, provenance = lineage.load_cache(self.output, self.data)
        np.testing.assert_array_equal(scores, self.fixture.scores)
        self.assertEqual(adapted.test_sha256, self.fixture.data.test_sha256)
        self.assertIn("dailybench_checkpoint_lineage_sha256", provenance)
        with self.assertRaisesRegex(ValueError, "weights.json is missing"):
            task2.load_cache(self.fixture.data, self.output / "base_predictions")
        with redirect_stdout(io.StringIO()):
            for kind in ("binary", "multiclass"):
                report = stacking.evaluate(kind, adapted, scores, provenance,
                                           self.output / kind, self.fixture.wildfc)
                self.assertEqual(report["primary"], "svm_rbf")
                self.assertEqual(report["held_out_sha256"], adapted.test_sha256)
        task2.load_cache(self.fixture.data, self.fixture.cache)
        self.assertEqual(old_hashes, {p.name: manifest_digest(p) for p in self.fixture.cache.glob("*.json")})


if __name__ == "__main__":
    unittest.main()
