"""Offline single-image inference for the eight-detector WildFC experiment."""

import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter, sleep
import warnings

from .config import CACHE, ROOT
from .manifests import manifest_digest

DETECTOR_ORDER = (
    "fatformer", "effort_chameleon", "effort_genimage", "community_forensics",
    "spai", "npr", "npr_progan", "safe",
)
CLASSIFIERS = (
    "svm_rbf", "svm_linear", "logistic_l2", "random_forest", "xgboost", "meta_mlp",
)
DEFAULT_EXPERIMENT = ROOT / "reports/wildfc_demo"
FEATURE_TRANSFORM = "ai_detector.ensemble.transform_scores"
_CPU_PREDICTION_LOCK = Lock()
CUDA_CAP_BYTES = 7_500_000_000
RSS_LIMIT_KIB = 8 * 1024**2
HOST_HEADROOM_KIB = 4 * 1024**2


class InferenceError(RuntimeError):
    """An input, artifact, or inference operation failed validation."""


@dataclass(frozen=True)
class Progress:
    detector: str
    completed: int
    total: int
    started: bool


@dataclass(frozen=True)
class DetectorPrediction:
    name: str
    score: float
    prediction: int
    seconds: float
    checkpoint_sha256: str
    inference_signature: dict
    peak_host_rss_bytes: int
    peak_cuda_allocated_bytes: int | None
    peak_cuda_reserved_bytes: int | None


@dataclass(frozen=True)
class DetectorRun:
    detectors: tuple[DetectorPrediction, ...]
    seconds: float
    image_sha256: str
    protocol_sha256: str
    device: str
    gpu_index: int | None
    sampled_aggregate_rss_bytes: int | None = None


@dataclass(frozen=True)
class EnsemblePrediction:
    classifier: str
    score: float
    prediction: int
    score_semantics: str
    decision_margin: float | None
    seconds: float
    artifact_sha256: str
    protocol_sha256: str


def _require(condition, message):
    if not condition:
        raise InferenceError(message)


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _artifact(root, relative):
    """Resolve only fixed artifact paths within the configured, trusted directory."""
    try:
        path = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise InferenceError(f"Cannot access experiment artifact {root / relative}: {exc}") from exc
    _require(path.is_relative_to(root) and path.is_file(),
             f"Invalid experiment artifact path: {root / relative}")
    return path


def _read_json(path):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    _require(isinstance(data, dict), f"Expected a JSON object in {path}")
    return data


def _score_matrix(raw_scores):
    import numpy as np

    try:
        values = np.asarray(raw_scores)
    except (TypeError, ValueError) as exc:
        raise InferenceError("Invalid detector score matrix") from exc
    _require(values.ndim == 2 and values.shape[0] > 0
             and values.shape[1] == len(DETECTOR_ORDER),
             "Expected all eight detector scores in protocol order for each image")
    _require(values.dtype.kind in "fiu" and np.isfinite(values).all()
             and ((0 <= values) & (values <= 1)).all(),
             "Detector scores must be finite numbers in [0, 1]")
    return values


def _validate_image(path):
    from PIL import Image

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            image.load()


@contextmanager
def _gpu_lock(device, gpu_index):
    if device == "cpu":
        yield ()
        return

    import fcntl

    # Keep the original cache-wide lock, including on NFS. Host-specific names
    # would bypass the lock still taken by training and benchmark processes.
    directory = CACHE / "detectors"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"gpu{gpu_index}_inference.lock"
    # NFS exclusive flock needs write access without append mode or truncation.
    with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o666), "r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield (stream.fileno(),)


def _start_detector(name, checkpoint, expected, image, device, gpu_index, work, lock_fds, *,
                    concurrent=False):
    work.mkdir(exist_ok=True)
    result = work / "result.json"
    result.unlink(missing_ok=True)
    command = [
        sys.executable, "-m", "ai_detector._inference_worker", name,
        str(checkpoint), str(image), str(result), device, "--parent-pid", str(os.getpid()),
    ]
    if concurrent:
        command.append("--concurrent")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_index) if device == "cuda:0" else "",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               NUMEXPR_NUM_THREADS="2")
    with (work / "expected.json").open("w", encoding="utf-8") as stream:
        json.dump(expected, stream)
    with (work / "worker.log").open("wb") as log:
        launch = subprocess.Popen if concurrent else subprocess.run
        return launch(command, cwd=ROOT, env=env, stdout=log,
                      stderr=subprocess.STDOUT, pass_fds=lock_fds)


def _read_detector(name, process, work):
    if process.returncode:
        with (work / "worker.log").open("rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 8192))
            detail = log.read().decode(errors="replace").strip()
        raise InferenceError(f"{name} worker exited with status {process.returncode}: {detail}")
    return DetectorPrediction(**_read_json(work / "result.json"))


def _reap(processes):
    for process in processes:
        if process.poll() is None:
            process.kill()
    for process in processes:
        process.wait()


def _run_detector(name, checkpoint, expected, image, device, gpu_index, work):
    with _gpu_lock(device, gpu_index) as lock_fds:
        process = _start_detector(name, checkpoint, expected, image, device, gpu_index, work, lock_fds)
        return _read_detector(name, process, work)


def _memory_kib(path, field):
    try:
        with path.open() as stream:
            return next(int(line.split()[1]) for line in stream if line.startswith(field))
    except (FileNotFoundError, ProcessLookupError, StopIteration):
        return None


@contextmanager
def _host_lock():
    import fcntl

    directory = CACHE / "detectors"
    directory.mkdir(parents=True, exist_ok=True)
    host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:20]
    path = directory / f"dailybench_{host}_host_training.lock"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o666), "r+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise InferenceError("Host memory reservation busy. Wait for the other job or select Sequential.") from exc
        yield stream.fileno()


def _run_concurrent(checkpoints, metadata, image, device, gpu_index, work, progress, accept):
    pending = iter(DETECTOR_ORDER)
    active = {}
    count = peak_kib = 0
    # Use the same exclusive reservation as sequential inference and legacy jobs.
    # Children inherit its descriptor, and never try to acquire the lock again.
    with _host_lock() as host_fd, _gpu_lock(device, gpu_index) as gpu_fds:
        lock_fds = (host_fd, *gpu_fds)
        try:
            available = _memory_kib(Path("/proc/meminfo"), "MemAvailable:")
            _require(available is not None and available >= 2 * RSS_LIMIT_KIB + HOST_HEADROOM_KIB,
                     "Concurrent inference needs 20 GiB available host memory. Select Sequential.")
            while count < len(DETECTOR_ORDER):
                for _ in range(2 - len(active)):
                    name = next(pending, None)
                    if name is None:
                        break
                    if progress:
                        progress(Progress(name, count, len(DETECTOR_ORDER), started=True))
                    directory = work / name
                    active[name] = _start_detector(name, checkpoints[name], metadata[name], image,
                                                   device, gpu_index, directory, lock_fds, concurrent=True)
                rss = [_memory_kib(Path(f"/proc/{process.pid}/status"), "VmRSS:") or 0
                       for process in active.values()]
                peak_kib = max(peak_kib, sum(rss))
                available = _memory_kib(Path("/proc/meminfo"), "MemAvailable:")
                _require(max(rss, default=0) <= RSS_LIMIT_KIB and sum(rss) <= 2 * RSS_LIMIT_KIB
                         and available is not None and available >= HOST_HEADROOM_KIB,
                         "Concurrent inference exceeded the host memory budget. Select Sequential.")
                for name, process in tuple(active.items()):
                    if process.poll() is not None:
                        result = _read_detector(name, process, work / name)
                        _require(result.peak_host_rss_bytes <= RSS_LIMIT_KIB * 1024,
                                 f"{name} exceeded the worker memory budget. Select Sequential.")
                        accept(name, result)
                        del active[name]
                        count += 1
                        if progress:
                            progress(Progress(name, count, len(DETECTOR_ORDER), started=False))
                if active:
                    sleep(.05)
        finally:
            _reap(tuple(active.values()))
    return peak_kib * 1024


@dataclass
class _Stacker:
    name: str
    estimator: object
    artifact_sha256: str
    mean: object = None
    scale: object = None

    def predict(self, scores):
        import numpy as np
        from scipy.special import expit
        from threadpoolctl import threadpool_limits
        from .ensemble import predict_meta, transform_scores

        scores = _score_matrix(scores)
        margins = None
        with _CPU_PREDICTION_LOCK, threadpool_limits(limits=2):
            if self.name == "meta_mlp":
                values = predict_meta(self.estimator, self.mean, self.scale, scores)
                semantics = "uncalibrated MLP sigmoid output"
            else:
                features = transform_scores(scores)
                if self.name.startswith("svm_"):
                    margins = np.asarray(self.estimator.decision_function(features))
                    _require(margins.shape == (len(scores),) and np.isfinite(margins).all(),
                             f"{self.name}: invalid decision margins")
                    values = expit(margins)
                    semantics = "uncalibrated sigmoid of SVM decision margin"
                else:
                    positive = list(self.estimator.classes_).index(1)
                    values = self.estimator.predict_proba(features)[:, positive]
                    semantics = "estimator class-1 score (calibration unverified)"
        values = np.asarray(values)
        _require(values.shape == (len(scores),) and np.isfinite(values).all()
                 and ((0 <= values) & (values <= 1)).all(),
                 f"{self.name}: invalid ensemble scores")
        return values, (margins > 0 if margins is not None else values > 0.5), margins, semantics


class InferenceBackend:
    """Use an operator-selected experiment directory containing trusted artifacts."""

    def __init__(self, experiment_dir=DEFAULT_EXPERIMENT):
        self.root = Path(experiment_dir).resolve()
        try:
            protocol_path = _artifact(self.root, "ensemble_8/protocol.json")
            with protocol_path.open("rb") as stream:
                self.protocol_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                self._protocol = json.load(stream)
            self._validate_protocol()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise InferenceError(f"Invalid experiment protocol in {self.root}: {exc}") from exc

    def _validate_protocol(self):
        protocol = self._protocol
        _require(isinstance(protocol, dict) and protocol.get("model_order") == list(DETECTOR_ORDER),
                 "Ensemble protocol detector order does not match the eight-detector experiment")
        for key in ("prediction_sha256", "detector_checkpoint_sha256"):
            hashes = protocol.get(key)
            _require(isinstance(hashes, dict) and set(hashes) == set(DETECTOR_ORDER)
                     and all(_sha256(value) for value in hashes.values()),
                     f"Invalid or incomplete {key} in ensemble protocol")
        _require(_sha256(protocol.get("manifest_sha256")), "Invalid protocol manifest SHA-256")
        _require(isinstance(protocol.get("mlp_config"), dict), "Missing protocol MLP configuration")

    def _prediction_metadata(self):
        manifest = _artifact(self.root, "splits/stacking_evaluation.jsonl")
        _require(manifest_digest(manifest) == self._protocol["manifest_sha256"],
                 "Evaluation manifest SHA-256 differs from ensemble protocol")
        metadata = {}
        for name in DETECTOR_ORDER:
            path = _artifact(self.root, f"base_predictions/{name}.json")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                _require(digest == self._protocol["prediction_sha256"][name],
                         f"{name}: cached predictions SHA-256 differs from ensemble protocol")
                stream.seek(0)
                cache = json.load(stream)
            checkpoint_hash = self._protocol["detector_checkpoint_sha256"][name]
            signature = cache.get("inference_signature") if isinstance(cache, dict) else None
            _require(isinstance(signature, dict) and signature.get("model") == name
                     and signature.get("device") in ("cuda:0", "cpu")
                     and isinstance(signature.get("weights"), dict) and signature["weights"]
                     and isinstance(signature.get("code"), dict) and signature["code"],
                     f"{name}: invalid cached inference signature")
            _require(cache.get("model") == name and cache.get("checkpoint_sha256") == checkpoint_hash
                     and cache.get("input_manifest_sha256") == self._protocol["manifest_sha256"],
                     f"{name}: cached predictions disagree with ensemble protocol")
            metadata[name] = dict(checkpoint_sha256=checkpoint_hash, inference_signature=signature)
        return manifest, metadata

    def infer_detectors(self, image_path, *, device="cpu", gpu_index=0, progress=None, workers=1):
        """Return ordered results and report completions from the calling thread."""
        _require(type(workers) is int and workers in (1, 2), "Choose one or two detector workers")
        _require(device in ("cpu", "cuda", "cuda:0"), "Device must be cpu, cuda, or cuda:0")
        _require(type(gpu_index) is int and gpu_index >= 0, "GPU index must be a nonnegative integer")
        device = "cuda:0" if device == "cuda" else device
        start = perf_counter()
        try:
            source = Path(image_path).resolve(strict=True)
            _require(source.is_file(), f"Image is not a regular file: {source}")
            with TemporaryDirectory(prefix="wildfc-inference-") as directory:
                work = Path(directory)
                image = work / "image"
                shutil.copyfile(source, image)
                try:
                    _validate_image(image)
                except Exception as exc:
                    raise InferenceError(f"Invalid image {source}: {exc}") from exc
                image_hash = manifest_digest(image)
                _, metadata = self._prediction_metadata()
                checkpoints = {
                    name: _artifact(self.root, f"checkpoints/{name}/finetuned.pt")
                    for name in DETECTOR_ORDER
                }
                results = {}

                def accept(name, result):
                    _require(result.name == name and result.prediction == int(result.score > 0.5)
                             and result.checkpoint_sha256 == metadata[name]["checkpoint_sha256"]
                             and result.inference_signature == {
                                 **metadata[name]["inference_signature"], "device": device
                             } and 0 <= result.score <= 1,
                             f"{name}: invalid detector worker result")
                    results[name] = result

                peak = None
                if workers == 2:
                    peak = _run_concurrent(checkpoints, metadata, image, device, gpu_index,
                                           work, progress, accept)
                else:
                    for index, name in enumerate(DETECTOR_ORDER):
                        if progress:
                            progress(Progress(name, index, len(DETECTOR_ORDER), started=True))
                        accept(name, _run_detector(name, checkpoints[name], metadata[name], image,
                                                   device, gpu_index, work / name))
                        if progress:
                            progress(Progress(name, index + 1, len(DETECTOR_ORDER), started=False))
                run = DetectorRun(tuple(results[name] for name in DETECTOR_ORDER), perf_counter() - start,
                                  image_hash, self.protocol_sha256, device,
                                  gpu_index if device != "cpu" else None, peak)
                self._run_scores(run)
                return run
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise InferenceError(f"Detector inference failed for {image_path}: {exc}") from exc

    def _run_scores(self, run):
        _require(isinstance(run, DetectorRun) and run.protocol_sha256 == self.protocol_sha256,
                 "Detector results belong to a different ensemble protocol")
        _require(tuple(result.name for result in run.detectors) == DETECTOR_ORDER,
                 "Expected all eight detector results in protocol order")
        _require(all(result.checkpoint_sha256 == self._protocol["detector_checkpoint_sha256"][result.name]
                     for result in run.detectors),
                 "Detector result checkpoint SHA-256 differs from ensemble protocol")
        return _score_matrix([[result.score for result in run.detectors]])

    def _load_classifier(self, name):
        _require(name in CLASSIFIERS, f"Unknown ensemble classifier: {name}")
        filename = "meta_classifier.pt" if name == "meta_mlp" else f"{name}.joblib"
        path = _artifact(self.root, f"ensemble_8/{filename}")
        try:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                if name == "meta_mlp":
                    return self._load_mlp(stream, digest)
                import joblib
                import sklearn
                from sklearn.exceptions import InconsistentVersionWarning

                _require(sklearn.__version__ == self._protocol.get("sklearn_version"),
                         f"scikit-learn version mismatch (installed {sklearn.__version__}, "
                         f"protocol {self._protocol.get('sklearn_version')})")
                if name == "xgboost":
                    import xgboost

                    _require(xgboost.__version__ == self._protocol.get("xgboost_version"),
                             f"XGBoost version mismatch (installed {xgboost.__version__}, "
                             f"protocol {self._protocol.get('xgboost_version')})")
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    saved = joblib.load(stream)
            _require(json.dumps(saved["protocol"], sort_keys=True)
                    == json.dumps(self._protocol, sort_keys=True)
                     and saved["model_order"] == list(DETECTOR_ORDER)
                     and saved["feature_transform"] == FEATURE_TRANSFORM,
                     "Serialized classifier protocol or feature transform mismatch")
            estimator = saved["estimator"]
            self._validate_estimator_type(name, estimator)
            method = "decision_function" if name.startswith("svm_") else "predict_proba"
            classes = list(estimator.classes_)
            _require(estimator.n_features_in_ == len(DETECTOR_ORDER)
                     and (classes == [0, 1] if name.startswith("svm_") else set(classes) == {0, 1})
                     and len(classes) == 2 and callable(getattr(estimator, method, None)),
                     "Incompatible estimator feature count, classes or prediction method")
            return _Stacker(name, estimator, digest)
        except Exception as exc:
            raise InferenceError(f"Cannot load classifier {name} from {path}: {exc}") from exc

    @staticmethod
    def _validate_estimator_type(name, estimator):
        if name == "xgboost":
            from xgboost import XGBClassifier

            _require(isinstance(estimator, XGBClassifier), "Expected an XGBoost classifier")
            return
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC, SVC

        if name == "random_forest":
            _require(isinstance(estimator, RandomForestClassifier), "Expected a random forest")
            return
        expected = {"logistic_l2": LogisticRegression, "svm_linear": LinearSVC, "svm_rbf": SVC}[name]
        _require(isinstance(estimator, Pipeline) and len(estimator.steps) == 2
                 and isinstance(estimator.steps[0][1], StandardScaler)
                 and isinstance(estimator.steps[1][1], expected),
                 f"Expected the saved {name} scaling and estimator pipeline")
        if name == "svm_rbf":
            _require(estimator.steps[1][1].kernel == "rbf", "Expected the RBF SVM kernel")

    def _load_mlp(self, stream, digest):
        import torch
        from .ensemble import MetaClassifier, DEFAULT_CONFIG

        saved = torch.load(stream, map_location="cpu", weights_only=True)
        _require(saved["model_order"] == list(DETECTOR_ORDER)
                 and saved["config"] == self._protocol["mlp_config"]
                 and saved["config"] == DEFAULT_CONFIG,
                 "MLP detector order or configuration mismatch")
        mean, scale = saved["mean"], saved["scale"]
        for value in (mean, scale):
            _require(value.shape == (len(DETECTOR_ORDER),) and value.dtype == torch.float32
                     and torch.isfinite(value).all().item(), "Invalid MLP normalization statistics")
        _require((scale > 0).all().item(), "Invalid MLP normalization scale")
        # Restore every parameter without random initialization in the caller.
        with torch.device("meta"):
            model = MetaClassifier(len(DETECTOR_ORDER))
        model.load_state_dict(saved["state_dict"], strict=True, assign=True)
        _require(all(value.dtype == torch.float32 and torch.isfinite(value).all().item()
                     for value in model.state_dict().values()), "Invalid MLP weights")
        return _Stacker("meta_mlp", model.eval(), digest, mean.numpy(), scale.numpy())

    def infer_ensemble(self, detector_run, classifier="svm_rbf"):
        """Evaluate a saved classifier against a reusable DetectorRun."""
        start = perf_counter()
        scores = self._run_scores(detector_run)
        stacker = self._load_classifier(classifier)
        try:
            values, classes, margins, semantics = stacker.predict(scores)
        except Exception as exc:
            raise InferenceError(f"{classifier} inference failed: {exc}") from exc
        return EnsemblePrediction(classifier, float(values[0]), int(classes[0]), semantics,
                                  None if margins is None else float(margins[0]),
                                  perf_counter() - start, stacker.artifact_sha256, self.protocol_sha256)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--classifier", choices=CLASSIFIERS, default="svm_rbf")
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), default="cpu")
    parser.add_argument("--gpu-index", type=int, default=0, help="CUDA index as used by finetune")
    parser.add_argument("--verify", action="store_true", help="Run workstation artifact regression checks")
    args = parser.parse_args(argv)
    if args.verify == (args.image is not None):
        parser.error("provide either an image or --verify")
    if args.gpu_index < 0:
        parser.error("--gpu-index must be nonnegative")

    def progress(event):
        if event.started:
            print(f"[{event.completed + 1}/{event.total}] {event.detector}", file=sys.stderr, flush=True)

    # Keep unexpected output from third-party libraries off the JSON stream.
    try:
        with redirect_stdout(sys.stderr):
            backend = InferenceBackend(args.experiment_dir)
            if args.verify:
                from .inference_verification import verify

                payload = verify(backend, device=args.device, gpu_index=args.gpu_index,
                                 progress=progress)
            else:
                run = backend.infer_detectors(args.image, device=args.device,
                                              gpu_index=args.gpu_index, progress=progress)
                payload = {"detector_run": asdict(run),
                           "ensemble": asdict(backend.infer_ensemble(run, args.classifier))}
        print(json.dumps(payload, allow_nan=False))
        return 0 if payload.get("passed", True) else 1
    except InferenceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from .inference import main as cli_main

    raise SystemExit(cli_main())
