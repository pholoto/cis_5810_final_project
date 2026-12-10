"""Run the frozen DailyBench stacking experiments without creating new partitions."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import ROOT, configure_environment
from .dailybench import LABELS, PARTITIONS, VIEWS, atomic, encode
from .dailybench_archives import DATASET, REVISION
from .inference import DEFAULT_EXPERIMENT, DETECTOR_ORDER, InferenceError, _sha256

DEFAULT_RUN = ROOT / "reports/dailybench/experiment"


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    atomic(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def read_view(path, expected_sha256=None):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Manifest SHA-256 mismatch for {path}")
    if not content.endswith(b"\n"):
        raise ValueError(f"Incomplete or empty manifest {path}")
    try:
        rows = [json.loads(line) for line in content.splitlines()]
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSONL manifest {path}: {exc}") from exc
    return digest, rows


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another experiment process holds {path}") from exc
        yield


@dataclass(frozen=True)
class Frozen:
    rows: list
    manifest_sha256: str
    test_sha256: str
    protocol_sha256: str

    @property
    def provenance(self):
        return {"dataset": DATASET, "dataset_revision": REVISION,
                "scope": "custom_dailybench_course_split",
                "manifest_sha256": self.manifest_sha256, "test_sha256": self.test_sha256,
                "task1_protocol_sha256": self.protocol_sha256}


def frozen(run):
    protocol_bytes = (run / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    summary = read_json(run / "dataset_summary.json")
    if (protocol.get("dataset"), protocol.get("revision"), protocol.get("scope")) != (
            DATASET, REVISION, "custom_course_repartition_of_benchmark_evaluation_images"):
        raise ValueError("Unexpected dataset, revision or protocol scope")
    for key in ("dataset", "revision", "seed", "inventory_sha256", "manifest_sha256"):
        if summary[key] != protocol[key]:
            raise ValueError(f"Dataset summary and frozen protocol disagree on {key}")
    hashes = protocol["manifest_sha256"]
    if (set(hashes) != set(VIEWS) or hashes["test.jsonl"] != protocol["shared_held_out_sha256"]
            or encode(protocol["partitions"]) != encode(PARTITIONS)):
        raise ValueError("Frozen protocol is missing required views or partition definitions")
    _, rows = read_view(run / "splits/all.jsonl", hashes["all.jsonl"])
    by_part = {part: [] for part in PARTITIONS}
    uniques = {key: set() for key in ("path", "sha256", "pixel_sha256")}
    groups = {key: {} for key in ("source_id", "source_sha256", "source_pixel_sha256", "leakage_group")}
    for row in rows:
        part = row["partition"]
        split, role, _ = PARTITIONS[part]
        if ((row["dataset"], row["dataset_revision"], row["split"], row["training_role"])
                != (DATASET, REVISION, split, role)
                or (row["label"], row["multiclass_label"]) != LABELS[row["category"]]
                or any(type(row[key]) is not int for key in ("label", "multiclass_label"))):
            raise ValueError(f"Invalid dataset, partition role or label at {row['path']}")
        path = Path(row["path"])
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Expected a repository-relative image path: {path}")
        for key in ("sha256", "pixel_sha256", "source_sha256", "source_pixel_sha256"):
            if not _sha256(row[key]):
                raise ValueError(f"Invalid {key} at {path}")
        for key, seen in uniques.items():
            if row[key] in seen:
                raise ValueError(f"Repeated {key} in frozen manifest: {path}")
            seen.add(row[key])
        for key, seen in groups.items():
            value = row[key]
            if not isinstance(value, str) or not value or seen.setdefault(value, part) != part:
                raise ValueError(f"Invalid or cross-partition {key} at {path}")
        by_part[part].append(row)
    for part, selected in by_part.items():
        if not selected or len(selected) != summary["counts"][part]["images"]:
            raise ValueError(f"Missing or inconsistent observations in {part}")
    selected = None
    for name, partitions in VIEWS.items():
        if name == "all.jsonl":
            continue
        _, view = read_view(run / "splits" / name, hashes[name])
        if view != [row for row in rows if row["partition"] in partitions]:
            raise ValueError(f"Frozen manifest view or SHA-256 mismatch for {name}")
        if name == "stacking_evaluation.jsonl":
            selected = view
    return Frozen(selected, hashes["stacking_evaluation.jsonl"], hashes["test.jsonl"],
                  hashlib.sha256(protocol_bytes).hexdigest())


def batch_sizes(values):
    batches = dict.fromkeys(DETECTOR_ORDER, 1)
    seen = set()
    for value in values:
        name, _, amount = value.partition("=")
        if name not in batches or name in seen or not amount.isdecimal() or not 1 <= int(amount) <= 32:
            raise ValueError(f"Invalid batch {value!r}; use unique DETECTOR=N assignments with 1 <= N <= 32")
        if name == "spai" and int(amount) != 1:
            raise ValueError("SPAI must use batch size 1 for arbitrary-resolution evaluation")
        batches[name] = int(amount)
        seen.add(name)
    return batches


def paths(args):
    args.run_dir = args.run_dir.resolve()
    args.wildfc = args.wildfc.resolve()
    args.output = (args.output or args.run_dir / "iteration2").resolve()
    args.predictions = (args.predictions or args.output / "base_predictions").resolve()
    args.checkpoint_dir = (args.checkpoint_dir or args.wildfc / "checkpoints").resolve()
    for out in (args.output, args.predictions):
        if any(out.is_relative_to(root) or root.is_relative_to(out)
               for root in (DEFAULT_EXPERIMENT.resolve(), args.wildfc, args.run_dir / "splits",
                            args.checkpoint_dir, ROOT / "data/wildfc")) or out == args.run_dir:
            raise ValueError(f"Choose an isolated DailyBench output directory: {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--wildfc", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predictions", type=Path)
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("verify-dataset", "checkpoints", "validate-cache", "transfer", "binary", "multiclass"):
        cmds.add_parser(name)
    for name in ("predict", "benchmark"):
        command = cmds.add_parser(name)
        command.add_argument("--detectors", nargs="+", choices=DETECTOR_ORDER, default=list(DETECTOR_ORDER))
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--gpu-index", type=int, default=0)
        command.add_argument("--batch", action="append", default=[], metavar="DETECTOR=N")
        if name == "benchmark":
            command.add_argument("--rows", type=int, default=24)
    args = parser.parse_args(argv)
    try:
        paths(args)
        configure_environment(offline=True)
        if args.command in ("predict", "benchmark"):
            batches = batch_sizes(args.batch)
            if args.gpu_index < 0 or len(set(args.detectors)) != len(args.detectors):
                raise ValueError("Use a nonnegative GPU index and unique detector names")
            if args.command == "benchmark" and not 1 <= args.rows <= 256:
                raise ValueError("Select 1–256 replay rows")
            # Fresh interpreter per detector. Set GPU visibility before importing PyTorch.
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu_index) if args.device == "cuda" else "",
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
            for detector in args.detectors:
                command = [
                    sys.executable, "-m", "ai_detector.dailybench_predictions", args.command,
                    detector, str(args.run_dir), str(args.wildfc), str(args.checkpoint_dir),
                    str(args.output), str(args.predictions), args.device,
                    str(args.gpu_index), str(batches[detector]), str(getattr(args, "rows", 0)),
                ]
                subprocess.run(command, cwd=ROOT, env=env, check=True)
            return 0

        from . import dailybench_predictions as predictions

        if args.command == "checkpoints":
            result = predictions.pin_checkpoints(args.wildfc, args.checkpoint_dir, args.predictions)
        else:
            data = frozen(args.run_dir)
            if args.command == "verify-dataset":
                result = {**data.provenance, "meta_training": sum(r["partition"] == "meta_train" for r in data.rows),
                          "held_out": sum(r["partition"] == "test" for r in data.rows)}
            else:
                scores, provenance = predictions.load_cache(data, args.predictions)
                if args.command == "validate-cache":
                    result = provenance
                else:
                    from .dailybench_stacking import evaluate
                    result = evaluate(args.command, data, scores, provenance, args.output, args.wildfc)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, InferenceError,
            subprocess.CalledProcessError) as exc:
        print(f"DailyBench {args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
