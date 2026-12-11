"""Run one detector in a fresh process so its memory and imports are reclaimed."""

import argparse
import ctypes
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
from time import perf_counter

from .config import UP, configure_environment
from .inference import CUDA_CAP_BYTES, DETECTOR_ORDER, DetectorPrediction, _read_json, _require
from .manifests import manifest_digest


def score_logits(logits, binary):
    if binary:
        _require(logits.numel() == 1, "Expected one binary logit")
        score = logits.sigmoid().item()
    else:
        _require(tuple(logits.shape) == (1, 2), "Expected two logits for one image")
        score = logits.softmax(-1)[0, 1].item()
    _require(0 <= score <= 1, "Invalid detector score")
    return float(score)


def predict(name, checkpoint, image_path, device, expected, *, concurrent=False):
    import torch
    from PIL import Image, ImageOps
    from .artifacts import inference_signature
    from .detectors import build_detector
    from .finetune import apply_updates

    start = perf_counter()
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _require(digest == expected["checkpoint_sha256"],
                 "Fine-tuned checkpoint SHA-256 differs from ensemble protocol")
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)

    _require(saved["model"] == name, "Wrong checkpoint model")
    config = saved["config"]
    if name == "spai":
        _require(config.get("microbatch") == 1, "SPAI requires the primary microbatch-1 checkpoint")
        previous = config.get("spai_config_sha256")
        if previous:
            _require(previous == manifest_digest(UP / "spai/configs/spai.yaml"),
                     "SPAI configuration changed since fine-tuning")

    cached = expected["inference_signature"]
    signature = inference_signature(name, device)
    _require(signature["weights"] == config["base_signature"],
             "Original weights differ from the fine-tuned checkpoint")
    # CPU is an explicit option even when the cache was generated on CUDA.
    _require(signature == {**cached, "device": device},
             "Original weights or inference code differ from cached prediction signature")

    torch.set_num_threads(2)
    is_cuda = device == "cuda:0"
    if is_cuda:
        _require(torch.cuda.is_available(), "Selected GPU unavailable")
        total = torch.cuda.get_device_properties(0).total_memory
        if concurrent:
            free, _ = torch.cuda.mem_get_info()
            _require(total >= 24 * 1024**3 and free >= CUDA_CAP_BYTES + 3 * 1024**3,
                     "Insufficient CUDA headroom for concurrent inference. Select Sequential.")
        torch.cuda.set_per_process_memory_fraction(min(CUDA_CAP_BYTES, int(total * 0.8)) / total)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    model, transform, metadata = build_detector(name, device)
    apply_updates(model, saved)
    model.eval()
    del saved
    with Image.open(image_path) as image:
        if name == "community_forensics":
            image = ImageOps.exif_transpose(image)
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        score = score_logits(model(tensor), metadata["binary"])

    return DetectorPrediction(
        name, score, int(score > 0.5), perf_counter() - start, digest, signature,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        torch.cuda.max_memory_allocated() if is_cuda else None,
        torch.cuda.max_memory_reserved() if is_cuda else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=DETECTOR_ORDER)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("device", choices=("cpu", "cuda:0"))
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--concurrent", action="store_true")
    args = parser.parse_args()
    if args.parent_pid is not None:
        # Arm Linux parent-death notification before model loading and check the fork/exec race.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "Cannot arm worker parent-death signal")
        _require(os.getppid() == args.parent_pid, "Detector supervisor has already exited")
    configure_environment(offline=True)
    data = predict(args.name, args.checkpoint, args.image, args.device,
                   _read_json(args.result.with_name("expected.json")), concurrent=args.concurrent)
    args.result.write_text(json.dumps(asdict(data), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
