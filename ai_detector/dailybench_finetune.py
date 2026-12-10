"""Train, continue, and evaluate eight WildFC-warm-started DailyBench detectors."""

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

from .config import CACHE, ROOT, configure_environment
from .dailybench_eval import DEFAULT_RUN, exclusive, frozen, read_json, write_json
from .dailybench_lineage import EPOCHS, load_cache, predict, registry, training_input
from .dailybench_predictions import pin_checkpoints, weight_lock
from .inference import DEFAULT_EXPERIMENT, DETECTOR_ORDER, InferenceError

MIB = 1024**2


def event(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def host_id():
    return hashlib.sha256(socket.gethostname().encode()).hexdigest()[:20]


@contextmanager
def supervisor_lock(gpu):
    """Reserve host capacity and coordinate both legacy and Task 2 GPU users."""
    directory = CACHE / "detectors"
    directory.mkdir(parents=True, exist_ok=True)
    host = host_id()
    paths = ((directory / f"dailybench_{host}_host_training.lock", fcntl.LOCK_EX | fcntl.LOCK_NB),
             (directory / f"gpu{gpu}_inference.lock", fcntl.LOCK_SH),
             (directory / f"dailybench_{host}_gpu{gpu}.lock", fcntl.LOCK_EX | fcntl.LOCK_NB))
    with ExitStack() as stack:
        locks = []
        for path, mode in paths:
            stream = stack.enter_context(path.open("a+"))
            try:
                fcntl.flock(stream, mode)
            except BlockingIOError as exc:
                raise ValueError(f"GPU or host reservation busy: {path}") from exc
            locks.append(stream.fileno())
        yield tuple(locks)


def validate_limits(args):
    if args.jobs < 1 or args.gpu_index < 0 or min(args.gpu_mib, args.host_mib, args.threads) < 1:
        raise ValueError("Positive job budgets and a nonnegative GPU index are required")
    cpus = min(args.cpu_total, len(os.sched_getaffinity(0)))
    for required, total, name in ((args.jobs * args.gpu_mib, args.gpu_total_mib, "GPU MiB"),
                                  (args.jobs * args.host_mib, args.host_total_mib, "host MiB"),
                                  (args.jobs * args.threads, cpus, "CPU threads")):
        if required > total:
            raise ValueError(f"{args.jobs} jobs reserve {required} {name}, above the limit of {total}; reduce jobs or budgets")
    if not 1 <= args.stop_after <= EPOCHS or args.save_every < 1 or args.windows < 1:
        raise ValueError("Invalid stop epoch, checkpoint interval or benchmark windows")


def rss(pid):
    try:
        with Path(f"/proc/{pid}/status").open() as stream:
            return next((int(line.split()[1]) * 1024 for line in stream if line.startswith("VmRSS:")), 0)
    except (ProcessLookupError, FileNotFoundError):
        return 0


def benchmark_directory(args):
    return args.output / "benchmarks" / host_id() / args.profile


def supervise(args, argv):
    validate_limits(args)
    queue = deque(args.detectors)
    failures = {}
    active = {}
    peaks = 0
    per_worker = args.host_mib * MIB
    combined = args.host_total_mib * MIB
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu_index), PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    with supervisor_lock(args.gpu_index) as inherited:
        if args.command == "benchmark" and benchmark_directory(args).exists():
            raise ValueError("Benchmark profile already exists on this host; choose a new --profile")
        start = monotonic()
        try:
            while active or queue:
                while queue and len(active) < args.jobs:
                    name = queue.popleft()
                    command = [sys.executable, "-u", "-m", "ai_detector.dailybench_finetune",
                               *argv, "--worker", name]
                    child = subprocess.Popen(command, cwd=ROOT, env=env, pass_fds=inherited)
                    active[name] = child
                measurements = {}
                for name, child in list(active.items()):
                    result = child.poll()
                    if result is not None:
                        if result:
                            failures.setdefault(name, f"worker exit {result}")
                        del active[name]
                    else:
                        measurements[name] = rss(child.pid)
                current = sum(measurements.values())
                peaks = max(peaks, current)
                exceeded = {name for name, measured in measurements.items() if measured > per_worker}
                if current > combined and measurements:
                    exceeded.add(max(measurements, key=measurements.get))
                for name in exceeded:
                    if name not in failures:
                        failures[name] = f"host RSS budget exceeded ({measurements[name]} bytes; aggregate {current})"
                        event({"model": name, "status": "resource_limit", "error": failures[name]})
                        active[name].terminate()
                if failures:
                    queue.clear()
                if active:
                    sleep(.2)
        finally:
            for child in active.values():
                child.terminate()
            for child in active.values():
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    seconds = monotonic() - start
    if args.command == "benchmark":
        directory = benchmark_directory(args)
        reports = {}
        for name in args.detectors:
            path = directory / name / "status.json"
            if path.exists():
                reports[name] = read_json(path)
        measured = [record for record in reports.values() if record.get("status") == "measured"]
        images = sum(item["images"] for item in measured)
        summary = {"profile": args.profile, "host": socket.gethostname(), "jobs": args.jobs,
                   "gpu_index": args.gpu_index, "planned_optimizer_windows": args.windows,
                   "host_total_mib": args.host_total_mib, "host_per_worker_mib": args.host_mib,
                   "gpu_total_mib": args.gpu_total_mib, "gpu_per_worker_mib": args.gpu_mib,
                   "threads_per_worker": args.threads, "aggregate_seconds": seconds,
                   "aggregate_images": images, "aggregate_images_per_second": images / max(seconds, 1e-9),
                   "peak_sampled_aggregate_rss_bytes": peaks, "detectors": reports, "failures": failures}
        write_json(directory / "summary.json", summary)
        event(summary)
    if failures:
        raise RuntimeError(f"Worker failures: {failures}. Resume from last.pt with the same training recipe.")


def worker(args):
    import torch
    from . import dailybench_training as training
    from .manifests import manifest_digest

    name = args.worker
    directory = (benchmark_directory(args) / name if args.command == "benchmark"
                 else args.output / "checkpoints" / name)
    phase_lock = args.run_dir / ".detector_training_locks" / f"{name}.lock"
    if args.command == "predict":
        phase_lock = args.output / ".prediction_workers" / f"{name}.lock"

    def interrupt(signum, frame):
        raise InterruptedError(f"Worker received signal {signum}; last committed checkpoint retained")

    if directory.resolve() != directory or phase_lock.parent.resolve() != phase_lock.parent:
        raise ValueError("Symlinked detector output or lock directory")
    signal.signal(signal.SIGTERM, interrupt)
    torch.set_num_interop_threads(1)
    with exclusive(phase_lock), exclusive(directory / ".worker.lock" if args.command != "predict"
                                         else directory / ".prediction.lock"):
        try:
            data = training_input(args.run_dir, frozen(args.run_dir))
            if args.command == "predict":
                event(predict(args.output, data, name, "cuda:0"))
                return
            if not torch.cuda.is_available():
                raise ValueError("Selected CUDA GPU is unavailable")
            capacity = torch.cuda.get_device_properties(0).total_memory
            if args.gpu_total_mib * MIB > .9 * capacity:
                raise ValueError("Aggregate CUDA budget must leave at least 10% of device memory free")
            torch.cuda.set_per_process_memory_fraction(args.gpu_mib * MIB / capacity)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            torch.set_num_threads(args.threads)
            parents = weight_lock(args.output / "parents")
            reference = parents["detectors"][name]
            parent, signature = training.parent_checkpoint(
                args.wildfc / "checkpoints" / name / "finetuned.pt", name, reference, "cuda:0")
            config = training.configuration(name, data.rows, data.frozen, data.manifest_sha256,
                                            reference, parents, parent, signature, "cuda:0")
            protocol = directory / "protocol.json"
            if protocol.exists() and read_json(protocol) != config:
                raise ValueError(f"Immutable training configuration differs: {protocol}")
            if not protocol.exists():
                write_json(protocol, config)
            seal = directory / training.SEAL
            if seal.exists() and args.command == "train":
                from .dailybench_lineage import completion
                completion(args.output, data, parents, name, verify_file=True)
                event({"model": name, "status": "already_complete", "epochs": EPOCHS})
                return
            start = monotonic()
            model, opt, keys = training.initialize(name, parent, config, "cuda:0")
            state_keys = set(model.state_dict())
            missing = set(keys) - state_keys
            nonpersistent = set(dict(model.named_buffers())) - state_keys
            if missing - nonpersistent or missing & set(parent["updates"]):
                raise ValueError(f"Unexpected missing checkpoint keys: {missing}")
            keys = sorted(set(keys) & state_keys)
            if missing:
                event({"model": name, "excluded_nonpersistent_buffers": sorted(missing)})
            del parent
            torch.set_num_threads(args.threads)

            def dataset(epoch):
                images = training.VerifiedImages(data.rows, training.train_transform(name), name)
                images.epoch = epoch
                images.seed = config["seed"]
                if "cv2" in sys.modules:
                    sys.modules["cv2"].setNumThreads(args.threads)
                return images

            setup_seconds = monotonic() - start
            result = training.train_loop(model, opt, keys, config, directory, "cuda:0", dataset,
                                         stop_after=args.stop_after, save_every=args.save_every,
                                         benchmark_windows=args.windows if args.command == "benchmark" else 0)
            if args.command == "benchmark":
                training.progress(directory, {**result, "setup_seconds": setup_seconds})
                return
            history = directory / "history.json"
            if not history.exists() or read_json(history) != result["history"]:
                write_json(history, result["history"])
            training.publish_final(directory, config, result)
            training.progress(directory, {"status": "complete" if result["epochs_completed"] == EPOCHS else "paused",
                                          "model": name, "epochs": EPOCHS, "epochs_completed": result["epochs_completed"],
                                          "steps": result["steps"], "history_sha256": manifest_digest(directory / "history.json"),
                                          "elapsed_seconds": result["history"][-1]["elapsed_seconds"],
                                          "setup_seconds": setup_seconds, **training.memory(True)})
        except (torch.cuda.OutOfMemoryError, KeyboardInterrupt, InterruptedError) as exc:
            if args.command != "predict":
                last = directory / "last.pt"
                training.progress(directory, {
                    "status": "oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "interrupted",
                    "model": name, "error": str(exc), "resumable": last.exists(), "last_checkpoint": str(last),
                })
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            if args.command != "predict":
                training.progress(directory, {"status": "failed", "model": name, "error": str(exc),
                                              "resumable": (directory / "last.pt").exists()})
            raise


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--wildfc", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "status", "validate-final", "validate-cache", "binary", "multiclass"):
        commands.add_parser(name)
    for name in ("train", "benchmark", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--detectors", nargs="+", choices=DETECTOR_ORDER, default=list(DETECTOR_ORDER))
        command.add_argument("--gpu-index", type=int, default=0)
        command.add_argument("--jobs", type=int, default=1)
        command.add_argument("--gpu-mib", type=int, default=7152)
        command.add_argument("--gpu-total-mib", type=int, default=24576)
        command.add_argument("--host-mib", type=int, default=8192)
        command.add_argument("--host-total-mib", type=int, default=24576)
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--cpu-total", type=int, default=4)
        command.add_argument("--stop-after", type=int, default=EPOCHS)
        command.add_argument("--save-every", type=int, default=20)
        command.add_argument("--windows", type=int, default=5)
        command.add_argument("--profile", default="single")
        command.add_argument("--worker", choices=DETECTOR_ORDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        args.run_dir, args.wildfc = args.run_dir.resolve(), args.wildfc.resolve()
        args.output = (args.output or args.run_dir / "iterations_3_4").resolve()
        if (any(args.output.is_relative_to(path.resolve()) or path.resolve().is_relative_to(args.output)
                for path in (args.wildfc, DEFAULT_EXPERIMENT, args.run_dir / "splits", args.run_dir / "iteration2",
                             args.run_dir / ".detector_training_locks", ROOT / "data"))
                or args.output == args.run_dir or not args.output.is_relative_to(args.run_dir)):
            raise ValueError("Use a separate Iterations 3–4 directory under the DailyBench run")
        protected = ("checkpoints", "parents", "benchmarks", "base_predictions", "iteration3", "iteration4")
        if any((args.output / path).resolve() != args.output / path for path in protected):
            raise ValueError("Use ordinary subdirectories for DailyBench continuation artifacts")
        if args.command in ("train", "benchmark", "predict"):
            if (len(set(args.detectors)) != len(args.detectors) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.profile)
                    or (args.command == "predict" and args.jobs != 1)):
                raise ValueError("Use distinct detectors and a simple profile name. Predict supports one worker per host.")
            validate_limits(args)
            if args.worker:
                configure_environment(offline=True)
                worker(args)
            else:
                supervise(args, argv)
            return 0
        if args.command == "status":
            result = {}
            for name in DETECTOR_ORDER:
                directory = args.output / "checkpoints" / name
                for filename in ("complete.json", "status.json"):
                    path = directory / filename
                    if path.is_file():
                        result[name] = read_json(path)
                        if filename == "complete.json":
                            result[name]["status"] = "complete"
                        break
                else:
                    result[name] = {"status": "pending"}
            event(result)
            return 0

        configure_environment(offline=True)
        data = training_input(args.run_dir, frozen(args.run_dir))
        if args.command in ("verify", "validate-final"):
            parents = pin_checkpoints(args.wildfc, args.wildfc / "checkpoints", args.output / "parents")
            if args.command == "verify":
                from .dailybench_training import parent_checkpoint
                for name in DETECTOR_ORDER:
                    parent_checkpoint(args.wildfc / "checkpoints" / name / "finetuned.pt", name,
                                      parents["detectors"][name], "cpu")
                    event({"model": name, "status": "verified_parent",
                           "checkpoint_sha256": parents["detectors"][name]["checkpoint_sha256"]})
                event({"training_manifest_sha256": data.manifest_sha256, "training_rows": len(data.rows),
                       "held_out_sha256": data.frozen.test_sha256, "planned_epochs": EPOCHS})
            else:
                event(registry(args.output, data, publish=True))
        else:
            adapted, scores, provenance = load_cache(args.output, data)
            if args.command == "validate-cache":
                event(provenance)
            else:
                from .dailybench_stacking import evaluate
                stage = "iteration3" if args.command == "binary" else "iteration4"
                event(evaluate(args.command, adapted, scores, provenance, args.output / stage, args.wildfc))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, InferenceError) as exc:
        print(f"DailyBench continuation {args.command}: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("DailyBench continuation interrupted. Resume from the last committed checkpoint.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
