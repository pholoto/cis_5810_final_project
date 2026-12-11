"""Image validation, session results and benchmark data for the WildFC demo."""

from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

from PIL import Image, ImageOps

from .inference import CLASSIFIERS, DETECTOR_ORDER, DetectorRun

MAX_UPLOAD_MIB = 16
MAX_EDGE = 6_000
MAX_PIXELS = 16_000_000
FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
CLASSIFIER_LABELS = {
    "svm_rbf": "RBF SVM",
    "svm_linear": "Linear SVM",
    "logistic_l2": "L2 logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "meta_mlp": "MLP",
}
DETECTOR_LABELS = dict(zip(DETECTOR_ORDER, (
    "FatFormer", "Effort (Chameleon)", "Effort (GenImage)", "Community Forensics",
    "SPAI", "NPR", "NPR (ProGAN)", "SAFE",
), strict=True))
METRICS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "macro_f1": "Macro F1",
    "roc_auc": "ROC AUC",
}


class DemoError(ValueError):
    """Invalid input or unavailable demo data."""


@dataclass(frozen=True)
class Upload:
    data: bytes
    sha256: str
    suffix: str
    size: tuple[int, int]
    preview: Image.Image


def validate_upload(data):
    if not data or len(data) > MAX_UPLOAD_MIB * 1024**2:
        raise DemoError(f"Choose a nonempty image no larger than {MAX_UPLOAD_MIB} MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=list(FORMATS)) as image:
                size = image.size
                if max(size) > MAX_EDGE or math.prod(size) > MAX_PIXELS:
                    raise DemoError("Choose an image up to 6,000 pixels per side and 16 megapixels.")
                if getattr(image, "n_frames", 1) != 1:
                    raise DemoError("Choose a single still image.")
                suffix = FORMATS[image.format]
                image.verify()
            with Image.open(BytesIO(data), formats=list(FORMATS)) as image:
                preview = ImageOps.exif_transpose(image)
                preview.thumbnail((960, 960))
                preview = preview.convert("RGBA" if "A" in preview.getbands() else "RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DemoError("The image exceeds Pillow’s safe decompression limits.") from exc
    except DemoError:
        raise
    except (OSError, SyntaxError, EOFError, ValueError) as exc:
        raise DemoError("The file could not be decoded as a JPEG, PNG or WebP image.") from exc
    return Upload(data, hashlib.sha256(data).hexdigest(), suffix, size, preview)


@dataclass(frozen=True)
class AnalysisInput:
    image_sha256: str
    device: str
    gpu_index: int | None
    experiment: Path


@dataclass
class DemoSession:
    key: AnalysisInput | None = None
    run: DetectorRun | None = None
    ensembles: dict = field(default_factory=dict)
    running: bool = False

    def select(self, key):
        if key != self.key:
            self.key = key
            self.run = None
            self.ensembles.clear()

    @property
    def can_analyze(self):
        return self.key is not None and self.run is None and not self.running

    def analyze(self, backend, upload, progress, *, workers=1):
        if not self.can_analyze:
            return
        key = self.key
        if upload.sha256 != key.image_sha256:
            raise DemoError("The selected image changed. Select it again before analyzing.")
        self.running = True
        try:
            with TemporaryDirectory(prefix="wildfc-demo-") as directory:
                path = Path(directory) / f"image{upload.suffix}"
                path.write_bytes(upload.data)
                run = backend.infer_detectors(path, device=key.device,
                                               gpu_index=key.gpu_index or 0, progress=progress,
                                               **({"workers": workers} if workers != 1 else {}))
            if self.key == key:
                self.run = run
        finally:
            self.running = False

    def classify(self, backend, classifier, *, cache_key=None):
        if self.run is None:
            raise DemoError("Analyze an image before choosing a result.")
        key = classifier if cache_key is None else cache_key
        if key not in self.ensembles:
            self.ensembles[key] = backend.infer_ensemble(self.run, classifier)
        return self.ensembles[key]


def load_benchmark(experiment):
    directory = experiment / "ensemble_8"
    try:
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        count = protocol["test_count"]
        if type(count) is not int or count < 1 or protocol["model_order"] != list(DETECTOR_ORDER):
            raise ValueError("Invalid held-out count or detector order")
        for name in (*DETECTOR_ORDER, *CLASSIFIERS):
            record = metrics[name]
            if record.get("count", count) != count:
                raise ValueError(f"Inconsistent held-out count for {name}")
            if any(type(record[key]) not in (float, int) or not 0 <= record[key] <= 1
                   for key in METRICS):
                raise ValueError(f"Invalid benchmark metrics for {name}")
            keys = ("tn", "fp", "fn", "tp")
            if all(key in record for key in keys):
                values = [record[key] for key in keys]
                if any(type(value) is not int or value < 0 for value in values) or sum(values) != count:
                    raise ValueError(f"Invalid confusion counts for {name}")
        return count, metrics
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DemoError(f"Cannot read the WildFC benchmark from {directory} ({exc}).") from exc
