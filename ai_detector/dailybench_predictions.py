"""Bulk extraction and validation of one frozen detector's DailyBench scores."""

from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import io
import json
import math
import os
from pathlib import Path
import random
import resource
import socket
import sys
from time import perf_counter

from .config import CACHE, ROOT, UP, configure_environment
from .dailybench import atomic, encode
from .dailybench_eval import exclusive, frozen, read_json, read_view, write_json
from .inference import DETECTOR_ORDER, InferenceBackend, _sha256
from .manifests import manifest_digest

SCHEMA = 1
CHUNK_IMAGES = 32
ALIGNMENT = ("path", "sha256", "pixel_sha256", "label")
REPLAY_ATOL = 1e-4


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def pin_checkpoints(wildfc, directory, predictions):
    """Use the completed WildFC protocol as the expected checkpoint authority."""
    backend = InferenceBackend(wildfc)
    _, expected = backend._prediction_metadata()
    for name, record in expected.items():
        path = directory / name / "finetuned.pt"
        if manifest_digest(path) != record["checkpoint_sha256"]:
            raise ValueError(f"{name}: checkpoint SHA-256 differs from the WildFC protocol ({path})")
    value = {"schema": SCHEMA, "reference_protocol_sha256": backend.protocol_sha256,
             "reference_manifest_sha256": backend._protocol["manifest_sha256"],
             "reference_prediction_sha256": backend._protocol["prediction_sha256"],
             "detector_order": list(DETECTOR_ORDER), "detectors": expected}
    path = predictions / "weights.json"
    with exclusive(predictions / ".weights.lock"):
        if path.exists() and read_json(path) != value:
            raise ValueError(f"{path}: different checkpoint lineage; choose another --predictions path")
        if not path.exists():
            write_json(path, value)
    return value


def weight_lock(predictions):
    path = predictions / "weights.json"
    if not path.is_file():
        raise ValueError(f"{path} is missing; run checkpoints first")
    value = read_json(path)
    if (value.get("schema") != SCHEMA or value.get("detector_order") != list(DETECTOR_ORDER)
            or set(value.get("detectors", {})) != set(DETECTOR_ORDER)
            or not _sha256(value.get("reference_protocol_sha256"))
            or not _sha256(value.get("reference_manifest_sha256"))
            or set(value.get("reference_prediction_sha256", {})) != set(DETECTOR_ORDER)):
        raise ValueError("Invalid frozen checkpoint registry")
    for name in DETECTOR_ORDER:
        entry = value["detectors"][name]
        signature = entry["inference_signature"]
        if (not _sha256(entry["checkpoint_sha256"])
                or not _sha256(value["reference_prediction_sha256"][name])
                or signature.get("model") != name or signature.get("device") not in ("cuda:0", "cpu")
                or any(not isinstance(signature.get(key), dict) or not signature[key]
                       or not all(_sha256(h) for h in signature[key].values())
                       for key in ("weights", "code"))):
            raise ValueError(f"{name}: invalid checkpoint or inference signature")
    return value


def finite(value, low=0, high=math.inf):
    return type(value) in (float, int) and math.isfinite(value) and low <= value <= high


def validate_rows(rows, results, start=0):
    if not isinstance(results, list) or start + len(results) > len(rows):
        raise ValueError("Invalid prediction row count")
    for i, actual in enumerate(results, start):
        expected = rows[i]
        if (type(actual.get("index")) is not int or actual["index"] != i
                or any(actual[key] != expected[key] for key in ALIGNMENT)
                or type(actual["label"]) is not int):
            raise ValueError(f"Prediction alignment mismatch at row {i + 1}: {expected['path']}")
        score = actual["score"]
        if not finite(score, high=1) or type(actual["prediction"]) is not int or actual["prediction"] != int(score > 0.5):
            raise ValueError(f"Invalid continuous score or threshold label at row {i + 1}: {expected['path']}")


def identity(data, weights, name, runtime, batch):
    checkpoint = weights["detectors"][name]
    return {
        "schema": SCHEMA, "model": name, **data.provenance,
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "reference_protocol_sha256": weights["reference_protocol_sha256"],
        "inference_signature": {**checkpoint["inference_signature"], "device": runtime["device"]},
        "configuration": {"batch_size": batch, "eval_mode": True, "precision": "float32",
                          "orientation": "EXIF transpose" if name == "community_forensics" else "as stored",
                          "tf32": False, "adapter_seed": 42, "runtime": runtime,
                          "bulk_code_sha256": manifest_digest(Path(__file__))},
    }


def completed(path, data, weights, name, expected=None):
    if not path.is_file():
        raise ValueError(f"{name}: completed predictions are missing at {path}; run predict")
    content = path.read_bytes()
    value = json.loads(content)
    if set(value) != {"provenance", "model_metadata", "timing", "results", "payload_sha256"}:
        raise ValueError(f"{name}: invalid completed cache schema at {path}")
    digest = value.pop("payload_sha256")
    if digest != fingerprint(value):
        raise ValueError(f"{name}: completed cache payload SHA-256 mismatch at {path}")
    saved = value["provenance"]
    config = saved["configuration"]
    runtime = config["runtime"]
    batch = config["batch_size"]
    if (runtime.get("device") not in ("cpu", "cuda:0") or not isinstance(runtime.get("versions"), dict)
            or type(batch) is not int or not 1 <= batch <= (1 if name == "spai" else 32)
            or saved != identity(data, weights, name, runtime, batch)
            or (expected is not None and saved != expected)):
        raise ValueError(f"{name}: stale or incompatible prediction provenance at {path}; use a fresh cache")
    if len(value["results"]) != len(data.rows):
        raise ValueError(f"{name}: incomplete prediction cache at {path}")
    validate_rows(data.rows, value["results"])
    metadata = value["model_metadata"]
    if (type(metadata.get("binary")) is not bool or not metadata.get("transform") or not metadata.get("score")
            or metadata.get("device") != runtime["device"]):
        raise ValueError(f"{name}: invalid model or preprocessing metadata")
    if (value["timing"].get("images") != len(data.rows)
            or not all(finite(value["timing"].get(key)) for key in
                       ("scoring_seconds", "images_per_second", "last_attempt_seconds", "last_model_load_seconds"))):
        raise ValueError(f"{name}: invalid prediction timing metadata")
    return value, hashlib.sha256(content).hexdigest()


def load_cache(data, predictions):
    import numpy as np

    weights = weight_lock(predictions)
    detector_meta = {}
    columns = []
    for name in DETECTOR_ORDER:
        value, digest = completed(predictions / f"{name}.json", data, weights, name)
        columns.append([row["score"] for row in value["results"]])
        detector_meta[name] = dict(value["provenance"], prediction_sha256=digest,
                                   model_metadata=value["model_metadata"], timing=value["timing"])
    if len({encode(item["configuration"]["runtime"]) for item in detector_meta.values()}) != 1:
        raise ValueError("Detector caches mix runtime or device configurations; use one experiment configuration")
    return np.asarray(columns, dtype=np.float64).T, {
        **data.provenance, "detector_order": list(DETECTOR_ORDER),
        "reference_protocol_sha256": weights["reference_protocol_sha256"], "detectors": detector_meta,
        "observation_count": len(data.rows),
    }


def read_journal(path, header, rows):
    if not path.exists():
        atomic(path, encode(header))
        return [], 0.0
    results = []
    seconds = 0.0
    with path.open("r+b") as stream:
        first = stream.readline()
        if not first.endswith(b"\n") or json.loads(first) != header:
            raise ValueError(f"Stale partial cache at {path}; preserve it and use a fresh prediction directory")
        offset = stream.tell()
        for line in stream:
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            chunk = json.loads(line)
            digest = chunk.pop("sha256")
            if digest != fingerprint(chunk) or not finite(chunk["seconds"]) or not chunk["rows"]:
                raise ValueError(f"Corrupt complete prediction chunk at {path}:{offset}")
            validate_rows(rows, chunk["rows"], len(results))
            results.extend(chunk["rows"])
            seconds += chunk["seconds"]
            offset += len(line)
    return results, seconds


@contextmanager
def gpu_lock(gpu_index):
    """Coexist with legacy exclusive cache-wide locks and isolate GPUs by host."""
    directory = CACHE / "detectors"
    directory.mkdir(parents=True, exist_ok=True)
    host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:20]
    with (directory / f"gpu{gpu_index}_inference.lock").open("a+") as legacy:
        fcntl.flock(legacy, fcntl.LOCK_SH)
        with exclusive(directory / f"dailybench_{host}_gpu{gpu_index}.lock"):
            yield


def runtime_metadata(device):
    import torch

    versions = {}
    for package in ("torch", "torchvision", "Pillow", "numpy", "timm", "transformers", "opencv-python-headless",
                    "opencv-python", "albumentations", "openai-clip", "safetensors", "pytorch_wavelets"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    runtime = {"device": device, "python": sys.version.split()[0], "versions": versions}
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("Selected GPU is unavailable")
        info = torch.cuda.get_device_properties(0)
        runtime.update(gpu=info.name, capability=[info.major, info.minor], cuda=torch.version.cuda,
                       cudnn=torch.backends.cudnn.version())
    return runtime


class Predictor:
    """Keep one existing adapter and its fine-tuned weights loaded for a batch stream."""

    def __init__(self, name, checkpoint, expected, device):
        import torch
        from .artifacts import inference_signature
        from .detectors import build_detector
        from .finetune import apply_updates

        start = perf_counter()
        torch.set_num_threads(2)
        if device == "cuda:0":
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(7_500_000_000, int(total * .8)) / total)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["checkpoint_sha256"]:
                raise ValueError(f"{name}: provided checkpoint SHA-256 differs from the pinned checkpoint")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        signature = inference_signature(name, device)
        if (saved["model"] != name or signature != expected["inference_signature"]
                or saved["config"]["base_signature"] != signature["weights"]):
            raise ValueError(f"{name}: upstream weights, source revision, architecture or inference signature changed")
        if name == "spai":
            config = saved["config"]
            previous = config.get("spai_config_sha256")
            if config.get("microbatch") != 1 or (previous and previous != manifest_digest(UP / "spai/configs/spai.yaml")):
                raise ValueError("SPAI requires the verified primary microbatch-1 checkpoint and configuration")
        self.model, self.transform, self.metadata = build_detector(name, device)
        apply_updates(self.model, saved)
        self.model.eval()
        del saved
        self.device = device
        self.name = name
        self.load_seconds = perf_counter() - start

    def __call__(self, rows):
        import torch
        from PIL import Image, ImageOps
        from ._inference_worker import score_logits

        tensors = []
        for row in rows:
            path = ROOT / row["path"]
            with path.open("rb") as stream:
                raw = stream.read(64 * 1024**2 + 1)
            if len(raw) > 64 * 1024**2 or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Image missing integrity requirements: {path}")
            with Image.open(io.BytesIO(raw)) as image:
                if self.name == "community_forensics":
                    image = ImageOps.exif_transpose(image)
                tensors.append(self.transform(image.convert("RGB")))
        with torch.inference_mode():
            inputs = (tensors[0].unsqueeze(0) if len(tensors) == 1 else torch.stack(tensors)).to(self.device)
            logits = self.model(inputs)
            if len(rows) == 1:
                return [score_logits(logits, self.metadata["binary"])]
            if self.metadata["binary"] and logits.shape in ((len(rows),), (len(rows), 1)):
                scores = logits.reshape(-1).sigmoid().tolist()
            elif not self.metadata["binary"] and tuple(logits.shape) == (len(rows), 2):
                scores = logits.softmax(-1)[:, 1].tolist()
            else:
                raise ValueError(f"{self.name}: unexpected shape {tuple(logits.shape)} for batch {len(rows)}")
        if any(not finite(value, high=1) for value in scores):
            raise ValueError(f"{self.name}: nonfinite or out-of-range score")
        return scores

    def resources(self):
        import torch

        cuda = self.device == "cuda:0"
        return {"peak_host_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}


def batches(predictor, rows, batch):
    for start in range(0, len(rows), batch):
        pending = rows[start:start + batch]
        scores = predictor(pending)
        if len(scores) != len(pending):
            raise ValueError("Detector returned the wrong number of continuous scores")
        yield from scores


def extraction(data, weights, name, path, expected, create_model):
    """Resume a verified prefix, then atomically publish the complete cache."""
    start = perf_counter()
    if path.exists():
        existing, _ = completed(path, data, weights, name, expected)
        print(f"{name}: reusing {len(existing['results'])} verified scores", flush=True)
        return existing["timing"]
    journal = path.with_suffix(".progress.jsonl")
    results, seconds = read_journal(journal, expected, data.rows)
    predictor = create_model()
    size = expected["configuration"]["batch_size"]
    with journal.open("ab") as stream:
        while len(results) < len(data.rows):
            index = len(results)
            pending = data.rows[index:index + CHUNK_IMAGES]
            before = perf_counter()
            scores = list(batches(predictor, pending, size))
            elapsed = perf_counter() - before
            chunk = [{**{key: row[key] for key in ALIGNMENT}, "index": i,
                      "score": score, "prediction": int(score > .5)}
                     for i, (row, score) in enumerate(zip(pending, scores, strict=True), index)]
            validate_rows(data.rows, chunk, index)
            block = {"rows": chunk, "seconds": elapsed}
            stream.write(encode(dict(block, sha256=fingerprint(block))))
            stream.flush()
            os.fsync(stream.fileno())
            results.extend(chunk)
            seconds += elapsed
            print(f"{name}: {len(results)}/{len(data.rows)} images, "
                  f"{len(results) / max(seconds, 1e-9):.2f} images/s", flush=True)
    timing = {"images": len(results), "scoring_seconds": seconds,
              "images_per_second": len(results) / max(seconds, 1e-9),
              "last_attempt_seconds": perf_counter() - start,
              "last_model_load_seconds": predictor.load_seconds, **predictor.resources()}
    value = {"provenance": expected, "model_metadata": predictor.metadata, "timing": timing, "results": results}
    write_json(path, dict(value, payload_sha256=fingerprint(value)))
    journal.unlink()
    return timing


def replay(name, data, weights, wildfc, expected, predictor, count):
    """Use only reserved WildFC stacking-training rows as numerical references."""
    source, rows = read_view(wildfc / "splits/stacking_evaluation.jsonl")
    file = wildfc / "base_predictions" / f"{name}.json"
    content = file.read_bytes()
    if (source != weights["reference_manifest_sha256"]
            or hashlib.sha256(content).hexdigest() != weights["reference_prediction_sha256"][name]):
        raise ValueError("WildFC replay source changed from the reference protocol")
    cached = json.loads(content)
    results = cached["results"]
    if len(results) != len(rows):
        raise ValueError("WildFC replay cache has a different row count")
    indices = [i for i, row in enumerate(rows) if row["split"] == "train" and row["training_role"] == "stacking"]
    if not indices:
        raise ValueError("WildFC replay needs reserved stacking rows")
    rng = random.Random(42)
    sample = sorted(rng.sample(indices, min(count, len(indices))))
    selected = [rows[i] for i in sample]
    references = []
    for i in sample:
        row, result = rows[i], results[i]
        if (any(row[key] != result[key] for key in ("path", "sha256", "label"))
                or not finite(result["score"], high=1)):
            raise ValueError(f"WildFC replay alignment mismatch at {row['path']}")
        references.append(result["score"])
    requested = expected["configuration"]["batch_size"]
    if requested > len(selected):
        raise ValueError("Choose at least as many replay observations as the requested batch size")
    # Warm up outside the measurement. Compare batching with both the cache and singleton scores.
    predictor(selected[:1])
    profiles = {}
    singleton = None
    for batch in dict.fromkeys((1, requested)):
        start = perf_counter()
        scores = list(batches(predictor, selected, batch))
        seconds = perf_counter() - start
        if singleton is None:
            singleton = scores
        error = max(abs(a - b) for a, b in zip(scores, references, strict=True))
        drift = max(abs(a - b) for a, b in zip(scores, singleton, strict=True))
        wrong = sum((a > .5) != (b > .5) or (a > .5) != (c > .5)
                    for a, b, c in zip(scores, references, singleton, strict=True))
        profiles[str(batch)] = {"seconds": seconds, "images_per_second": len(sample) / max(seconds, 1e-9),
                                "max_cache_error": error, "max_singleton_error": drift, "class_mismatches": wrong,
                                "estimated_scoring_seconds": len(data.rows) * seconds / len(sample),
                                "passed": error <= REPLAY_ATOL and drift <= REPLAY_ATOL and wrong == 0}
    return {"passed": all(p["passed"] for p in profiles.values()), "atol": REPLAY_ATOL,
            "provenance": expected, "source_manifest_sha256": source, "seed": 42,
            "sample": [{"path": row["path"], "sha256": row["sha256"]} for row in selected],
            "profiles": profiles, "model_load_seconds": predictor.load_seconds, **predictor.resources()}


def main():
    from contextlib import nullcontext

    action, name, run, wildfc, checkpoints, output, predictions, selector, gpu, batch, count = sys.argv[1:]
    run, wildfc, checkpoints, output, predictions = map(Path, (run, wildfc, checkpoints, output, predictions))
    gpu, batch, count = map(int, (gpu, batch, count))
    device = "cuda:0" if selector == "cuda" else "cpu"
    configure_environment(offline=True)
    try:
        data = frozen(run)
        weights = weight_lock(predictions)
        checkpoint = checkpoints / name / "finetuned.pt"
        benchmark = output / "benchmark" / f"{name}.json"
        directory = predictions if action == "predict" else benchmark.parent
        with exclusive(directory / f".{name}.lock"), (gpu_lock(gpu) if device == "cuda:0" else nullcontext()):
            runtime = runtime_metadata(device)
            expected = identity(data, weights, name, runtime, batch)
            if action == "benchmark":
                predictor = Predictor(name, checkpoint, expected, device)
                result = replay(name, data, weights, wildfc, expected, predictor, count)
                write_json(benchmark, result)
                if not result["passed"]:
                    raise ValueError(f"{name}: replay exceeded score tolerance or changed classes; see {benchmark}")
            else:
                path = predictions / f"{name}.json"
                if not path.exists() and batch > 1:
                    if not benchmark.is_file():
                        raise ValueError(f"{name}: run benchmark with the requested batch size first")
                    measured = read_json(benchmark)
                    if not measured["passed"] or measured["provenance"] != expected:
                        raise ValueError(f"{name}: batch requires a matching successful WildFC replay")
                if path.exists() and manifest_digest(checkpoint) != expected["checkpoint_sha256"]:
                    raise ValueError(f"{name}: checkpoint changed since the cache was created")
                result = extraction(data, weights, name, path, expected,
                                    lambda: Predictor(name, checkpoint, expected, device))
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        print(f"DailyBench {action} {name}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
