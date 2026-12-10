"""Validate the DailyBench continuation lineage and reuse the frozen prediction and evaluation code."""

from dataclasses import dataclass
from pathlib import Path

from .dailybench_eval import Frozen, exclusive, read_json, read_view, write_json
from .dailybench_predictions import completed, extraction, identity, runtime_metadata, weight_lock, Predictor
from .inference import DETECTOR_ORDER, _sha256
from .manifests import manifest_digest

EPOCHS = 20
FORMAT = "dailybench_warmstarted_delta_v1"


@dataclass(frozen=True)
class TrainingInput:
    frozen: Frozen
    manifest_sha256: str
    rows: list


def training_input(run, frozen_data):
    protocol = read_json(run / "protocol.json")
    digest, rows = read_view(run / "splits/detector_train.jsonl", protocol["manifest_sha256"]["detector_train.jsonl"])
    if manifest_digest(run / "protocol.json") != frozen_data.protocol_sha256:
        raise ValueError("Frozen protocol changed while opening the detector-training view")
    if (any((row["partition"], row["split"], row["training_role"]) != ("detector_train", "train", "detector")
            or type(row["label"]) is not int or type(row["multiclass_label"]) is not int
            or row["multiclass_label"] not in (0, 1, 2) or row["label"] != int(row["multiclass_label"] != 0)
            for row in rows)
            or {row["multiclass_label"] for row in rows} != {0, 1, 2}):
        raise ValueError("Expected the exact detector-training partition with all three categories and binary detector labels")
    # Task 2's frozen() verifies that all five views agree, including source and hash boundaries.
    return TrainingInput(frozen_data, digest, rows)


def completion(output, data, parents, name, *, verify_file=False):
    directory = output / "checkpoints" / name
    config_path = directory / "protocol.json"
    config = read_json(config_path)
    receipt = read_json(directory / "complete.json")
    history_path = directory / "history.json"
    history = read_json(history_path)
    parent = parents["detectors"][name]
    signature = config["inference_signature"]
    if (config["model"] != name or config["input_manifest_sha256"] != data.manifest_sha256
            or config["training_rows"] != len(data.rows) or config["dataset_provenance"] != data.frozen.provenance
            or config["epochs"] != EPOCHS or config["wildfc_checkpoint_sha256"] != parent["checkpoint_sha256"]
            or config["wildfc_protocol_sha256"] != parents["reference_protocol_sha256"]
            or signature != {**parent["inference_signature"], "device": config["runtime"]["device"]}
            or config["base_signature"] != signature["weights"]
            or receipt["model"] != name or receipt["format"] != FORMAT or receipt["epochs_completed"] != EPOCHS
            or receipt["config_sha256"] != manifest_digest(config_path)
            or receipt["history_sha256"] != manifest_digest(history_path)
            or [item["epoch"] for item in history] != list(range(1, EPOCHS + 1))
            or any(item["examples"] != len(data.rows) for item in history)
            or history[-1]["successful_updates"] != receipt["steps"]
            or not _sha256(receipt["checkpoint_sha256"]) or type(receipt["steps"]) is not int
            or not 1 <= receipt["steps"] <= EPOCHS * config["updates_per_epoch"]):
        raise ValueError(f"{name}: checkpoint completion or DailyBench/WildFC lineage mismatch")
    checkpoint = directory / "finetuned.pt"
    if verify_file:
        import hashlib
        import torch

        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["checkpoint_sha256"]:
                raise ValueError(f"{name}: final checkpoint SHA-256 differs from completion receipt")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        if (saved["model"] != name or saved["format"] != FORMAT or saved["config"] != config
                or saved["epoch"] != EPOCHS or saved["next_batch"] != 0
                or saved["steps"] != receipt["steps"] or not saved["updates"]
                or any(not isinstance(t, torch.Tensor) or not torch.isfinite(t).all().item()
                       for t in saved["updates"].values())):
            raise ValueError(f"{name}: invalid inference-compatible checkpoint payload")
    return {**receipt, "inference_signature": signature,
            "wildfc_checkpoint_sha256": parent["checkpoint_sha256"],
            "training_manifest_sha256": data.manifest_sha256}, checkpoint


def registry(output, data, *, publish=False):
    parents = weight_lock(output / "parents")
    entries = {name: completion(output, data, parents, name, verify_file=publish)[0]
               for name in DETECTOR_ORDER}
    value = {"scope": "dailybench_warmstarted_detectors", "epochs": EPOCHS,
             "detector_order": list(DETECTOR_ORDER), "dataset": data.frozen.provenance,
             "wildfc_protocol_sha256": parents["reference_protocol_sha256"],
             "detectors": entries}
    path = output / "base_predictions/lineage.json"
    if publish:
        with exclusive(path.with_name(".lineage.lock")):
            if not path.exists():
                write_json(path, value)
    if read_json(path) != value:
        raise ValueError("DailyBench classifier registry differs from validated checkpoint lineage")
    return value


@dataclass(frozen=True)
class Adapted(Frozen):
    lineage_sha256: str

    @property
    def provenance(self):
        return {**super().provenance, "dailybench_checkpoint_lineage_sha256": self.lineage_sha256,
                "continuation_inference_code_sha256": manifest_digest(Path(__file__)),
                "checkpoint_stage": "dailybench_warmstarted_detectors"}


def scoring_inputs(output, data):
    lineage = registry(output, data)
    from .dailybench_predictions import fingerprint

    digest = fingerprint(lineage)
    base = data.frozen
    return Adapted(base.rows, base.manifest_sha256, base.test_sha256, base.protocol_sha256, digest), {
        "reference_protocol_sha256": digest, "detectors": lineage["detectors"],
    }


def predict(output, data, name, device):
    adapted, weights = scoring_inputs(output, data)
    directory = output / "base_predictions"
    checkpoint = output / "checkpoints" / name / "finetuned.pt"
    path = directory / f"{name}.json"
    with exclusive(directory / f".{name}.lock"):
        runtime = runtime_metadata(device)
        expected = identity(adapted, weights, name, runtime, 1)
        if path.exists() and manifest_digest(checkpoint) != expected["checkpoint_sha256"]:
            raise ValueError(f"{name}: DailyBench checkpoint changed since prediction")
        return extraction(adapted, weights, name, path, expected,
                          lambda: Predictor(name, checkpoint, expected, device))


def load_cache(output, data):
    import numpy as np

    adapted, weights = scoring_inputs(output, data)
    results, columns = {}, []
    for name in DETECTOR_ORDER:
        value, digest = completed(output / f"base_predictions/{name}.json", adapted, weights, name)
        results[name] = dict(value["provenance"], prediction_sha256=digest,
                             training=weights["detectors"][name],
                             model_metadata=value["model_metadata"], timing=value["timing"])
        columns.append([row["score"] for row in value["results"]])
    from .dailybench import encode
    if len({encode(r["configuration"]["runtime"]) for r in results.values()}) != 1:
        raise ValueError("Post-training predictions mix inference runtimes")
    return adapted, np.asarray(columns, dtype=np.float64).T, {
        **adapted.provenance, "detector_order": list(DETECTOR_ORDER), "detectors": results,
        "observation_count": len(adapted.rows),
    }
