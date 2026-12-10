"""DailyBench continuation of the existing binary detector training recipes."""

from collections import Counter
import hashlib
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

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader

from .artifacts import inference_signature
from .config import ROOT, UP
from .dailybench_archives import MAX_IMAGE
from .dailybench_eval import read_json, write_json
from .dailybench_lineage import EPOCHS, FORMAT
from .dailybench_predictions import runtime_metadata
from .detectors import build_detector
from .finetune import Images, apply_updates, seed_all
from .manifests import manifest_digest
from .training_recipes import loss_for, parameter_groups, recipe, train_transform, trainable_model, training_mode

RESUME_FORMAT = "dailybench_continuation_state_v1"
SEAL = "complete.json"


class VerifiedImages(Images):
    def open(self, row):
        path = ROOT / row["path"]
        with path.open("rb") as stream:
            data = stream.read(MAX_IMAGE + 1)
        if len(data) > MAX_IMAGE or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Detector-training image changed: {path}")
        with Image.open(io.BytesIO(data)) as image:
            if self.name == "community_forensics":
                image = ImageOps.exif_transpose(image)
            return image.convert("RGB")


def parent_checkpoint(path, name, reference, device):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference["checkpoint_sha256"]:
            raise ValueError(f"{name}: WildFC checkpoint SHA-256 mismatch: {path}")
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    config = saved["config"]
    if (saved["model"] != name or saved.get("format") != "wildfc_trainable_delta_v1"
            or type(saved.get("epoch")) is not int or saved["epoch"] < 1
            or saved["epoch"] != config.get("epochs") or saved.get("next_batch") != 0
            or saved.get("steps", 0) < 1 or config.get("smoke_steps")):
        raise ValueError(f"{name}: expected a complete WildFC fine-tuned checkpoint")
    signature = inference_signature(name, device)
    if (signature != {**reference["inference_signature"], "device": device}
            or config["base_signature"] != signature["weights"]):
        raise ValueError(f"{name}: WildFC original weights or inference code changed")
    if name == "spai":
        actual = manifest_digest(UP / "spai/configs/spai.yaml")
        if config.get("microbatch") != 1 or config.get("spai_config_sha256") != actual:
            raise ValueError("SPAI requires its verified microbatch-1 training configuration")
    return saved, signature


def configuration(name, rows, data, manifest_sha256, reference, registry, parent, signature, device):
    old = parent["config"]
    config = recipe(name, EPOCHS)
    micro = old.get("microbatch", config["microbatch"])
    if type(micro) is not int or not 1 <= micro <= config["effective_batch"]:
        raise ValueError(f"{name}: incompatible WildFC microbatch {micro!r}")
    accumulation = math.ceil(config["effective_batch"] / micro)
    batches = math.ceil(len(rows) / micro)
    config.update(
        model=name, microbatch=micro, accumulation=accumulation, batches_per_epoch=batches,
        updates_per_epoch=math.ceil(batches / accumulation),
        sampling="shuffle without replacement; one draw per manifest row per epoch",
        seed=config.get("seed", 42), input_manifest_sha256=manifest_sha256,
        dataset_provenance=data.provenance,
        training_rows=len(rows), training_labels=dict(Counter(str(row["label"]) for row in rows)),
        training_categories=dict(Counter(row["category"] for row in rows)),
        wildfc_checkpoint_sha256=reference["checkpoint_sha256"],
        wildfc_protocol_sha256=registry["reference_protocol_sha256"],
        base_signature=signature["weights"], inference_signature=signature,
        precision=("torch.bfloat16" if torch.cuda.is_bf16_supported() else "torch.float16")
                  if device == "cuda:0" else "torch.float32",
        runtime=runtime_metadata(device),
        checkpoint_selection="fixed epoch 20; detector-training observations only",
        training_code_sha256={filename: manifest_digest(Path(__file__).with_name(filename))
                              for filename in ("dailybench_training.py", "training_recipes.py",
                                               "additional_training.py", "finetune.py")},
        source_revisions={path.parent.name: path.read_text().strip()
                          for path in sorted(UP.glob("*/REVISION"))},
    )
    for key in ("family", "effective_batch", "lr", "weight_decay", "smoothing",
                "warmup_fraction", "optimizer", "schedule", "betas", "seed",
                "min_lr", "warmup_lr"):
        if key in old and old[key] != config.get(key):
            raise ValueError(f"{name}: current training recipe differs from the WildFC parent on {key}")
    for code in ("training_recipes.py", "additional_training.py"):
        previous = old.get("adapter_sha256", {}).get(code)
        if previous and previous != config["training_code_sha256"][code]:
            raise ValueError(f"{name}: WildFC training adapter changed: {code}")
    if name == "spai":
        config["spai_config_sha256"] = old["spai_config_sha256"]
    return config


def initialize(name, parent, config, device):
    """Apply all WildFC updates before selecting parameters and creating the optimizer."""
    seed_all(config["seed"])
    model, _, _ = build_detector(name, device)
    apply_updates(model, parent)
    trainable_model(model, name)
    keys = (set(parent["updates"])
            | {key for key, value in model.named_parameters() if value.requires_grad}
            | {key for key, _ in model.named_buffers()})
    if config.get("optimizer"):
        from .additional_training import optimizer
        opt = optimizer(model, config)
    else:
        opt = torch.optim.AdamW(parameter_groups(model, config), lr=config["lr"],
                                weight_decay=config["weight_decay"])
    return model, opt, sorted(keys)


def learning_rate(opt, config, epoch, steps, total):
    if config.get("schedule"):
        from .additional_training import learning_rate as original_schedule
        original_schedule(opt, config, epoch, steps, total)
        return
    warm = round(config["warmup_fraction"] * total)
    factor = ((steps + 1) / max(1, warm) if steps < warm else
              (1 + math.cos(math.pi * (steps - warm) / max(1, total - warm))) / 2)
    rate = config["lr"] * factor
    if config["model"] == "safe":
        rate = max(1e-6, rate)
    for group in opt.param_groups:
        group["lr"] = rate


def rng_state(cuda):
    mode, state, index, has_gauss, gauss = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (mode, torch.tensor(state.astype(np.int64)), index, has_gauss, gauss),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if cuda else None}


def restore_rng(state):
    random.setstate(state["python"])
    mode, array, index, has_gauss, gauss = state["numpy"]
    np.random.set_state((mode, array.numpy().astype(np.uint32), index, has_gauss, gauss))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def atomic_checkpoint(path, state):
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        with tmp.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def memory(cuda):
    with Path("/proc/self/status").open() as stream:
        rss = next(int(line.split()[1]) * 1024 for line in stream if line.startswith("VmRSS:"))
    return {"host_rss_bytes": rss,
            "peak_host_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "cuda_allocated_bytes": torch.cuda.memory_allocated() if cuda else None,
            "cuda_reserved_bytes": torch.cuda.memory_reserved() if cuda else None,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}


def progress(output, record, *, persist=True):
    if persist:
        write_json(output / "status.json", record)
    print(json_event(record), flush=True)


def json_event(record):
    return json.dumps(record, allow_nan=False)


def restore(path, model, optimizer, scaler, config, keys):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    total = config["epochs"] * config["updates_per_epoch"]
    epoch, batch, steps = (saved[key] for key in ("epoch", "next_batch", "steps"))
    if (saved["format"] != RESUME_FORMAT or saved["config"] != config
            or saved["model"] != config["model"] or set(saved["updates"]) != set(keys)
            or any(type(i) is not int for i in (epoch, batch, steps))
            or not 0 <= epoch <= config["epochs"] or not 0 <= batch < config["batches_per_epoch"]
            or batch % config["accumulation"] or (epoch == config["epochs"] and batch)
            or not 0 <= steps <= epoch * config["updates_per_epoch"] + batch // config["accumulation"]
            or len(saved["history"]) != epoch or saved["seen"] != batch * config["microbatch"]
            or not math.isfinite(saved["loss_sum"])
            or saved["scheduler"] != {"total_updates": total, "completed_updates": steps,
                                     "lr": [group["lr"] for group in saved["optimizer"]["param_groups"]]}):
        raise ValueError(f"Incompatible checkpoint or training position in {path}")
    apply_updates(model, saved)
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    return {key: saved[key] for key in ("epoch", "next_batch", "steps", "history", "loss_sum",
                                       "seen", "elapsed_seconds", "rng")}


def train_loop(model, opt, keys, config, output, device, dataset_for_epoch, *,
               stop_after=EPOCHS, save_every=20, benchmark_windows=0,
               loss_fn=loss_for, mode_fn=training_mode):
    """Commit only completed accumulation windows. Mid-window failures replay from disk."""
    output.mkdir(parents=True, exist_ok=True)
    cuda = device == "cuda:0"
    name, epochs = config["model"], config["epochs"]
    if not 1 <= stop_after <= epochs or save_every < 1 or benchmark_windows < 0:
        raise ValueError("Invalid training stop or checkpoint interval")
    if benchmark_windows > stop_after * config["updates_per_epoch"]:
        raise ValueError("Benchmark windows exceed the scheduled optimizer windows")
    total = epochs * config["updates_per_epoch"]
    accum, micro = config["accumulation"], config["microbatch"]
    amp = torch.bfloat16 if config["precision"] == "torch.bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp == torch.float16, init_scale=128.0)
    last = output / "last.pt"
    start = perf_counter()
    restored = None
    state = {"epoch": 0, "next_batch": 0, "steps": 0, "history": [],
             "loss_sum": 0.0, "seen": 0, "elapsed_seconds": 0.0}
    if last.exists() and not benchmark_windows:
        restored = restore(last, model, opt, scaler, config, keys)
        state.update(restored)
        progress(output, {"status": "resumed", "model": name, "epoch": state["epoch"] + 1,
                          "epochs": epochs, "next_batch": state["next_batch"],
                          "steps": state["steps"], "host": socket.gethostname()})
    elif not benchmark_windows:
        marker = output / "resume_required.json"
        if marker.exists() or list(output.glob("epoch-*.pt")) or (output / "history.json").exists():
            raise ValueError(f"Missing {last} for an existing run; restore the training state")

    elapsed_before = state["elapsed_seconds"]
    first_epoch, first_batch = state["epoch"], state["next_batch"]
    history = state["history"]
    steps = state["steps"]
    seen_attempt = windows = 0

    def save(epoch, batch, loss_sum, seen, *, snapshot=False):
        values = model.state_dict()
        # Synchronous serialization can reuse CPU tensor storage safely. The GPU
        # copies transfer only the delta and buffers needed by downstream inference.
        updates = {key: values[key].detach().cpu() for key in keys}
        state = {"format": FORMAT, "model": name, "config": config, "updates": updates,
                 "epoch": epoch, "next_batch": batch, "steps": steps}
        if snapshot:
            atomic_checkpoint(output / f"epoch-{epoch:02d}.pt", state)
        atomic_checkpoint(last, {
            **state, "format": RESUME_FORMAT, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
            "scheduler": {"total_updates": total, "completed_updates": steps,
                          "lr": [group["lr"] for group in opt.param_groups]},
            "history": history, "loss_sum": loss_sum, "seen": seen,
            "elapsed_seconds": elapsed_before + perf_counter() - start, "rng": rng_state(cuda),
        })
        print(json_event({"event": "checkpoint", "model": name, "epoch_completed": epoch,
                          "next_batch": batch, "steps": steps, "path": str(last)}), flush=True)

    if restored is None and not benchmark_windows:
        save(0, 0, 0.0, 0)
        write_json(output / "resume_required.json", {"state": last.name})
    if first_epoch >= stop_after:
        return {"epochs_completed": first_epoch, "steps": steps, "history": history}

    for epoch in range(first_epoch, stop_after):
        seed_all(config["seed"] + epoch)
        dataset = dataset_for_epoch(epoch)
        mode_fn(model, name)
        generator = torch.Generator().manual_seed(config["seed"] + epoch)
        loader = DataLoader(dataset, batch_size=micro, shuffle=True, generator=generator, num_workers=0)
        if len(loader) != config["batches_per_epoch"]:
            raise ValueError("Training loader no longer matches the planned schedule")
        opt.zero_grad(set_to_none=True)
        offset = first_batch if epoch == first_epoch else 0
        loss_sum = state["loss_sum"] if offset else 0.0
        seen = state["seen"] if offset else 0
        stream = iter(loader)
        # Replay only the CPU input prefix to advance stateful upstream augmentations.
        # The saved model/optimizer already includes those GPU updates.
        for _ in range(offset):
            next(stream)
        if restored is not None and offset:
            restore_rng(restored["rng"])
        for batch, (x, y) in enumerate(stream, offset):
            if batch % accum == 0:
                learning_rate(opt, config, epoch, steps, total)
            seed_all(config["seed"] + epoch * 1000000 + batch)
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=amp, enabled=cuda):
                loss = loss_fn(model, x, y, name, config)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise ValueError("Nonfinite detector-training loss")
            last_batch = batch + 1 == len(loader)
            window = min(accum, len(loader) - batch // accum * accum)
            scaler.scale(loss / window).backward()
            seen += len(y)
            seen_attempt += len(y)
            loss_sum += value * len(y)
            boundary = (batch + 1) % accum == 0 or last_batch
            if boundary:
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                steps += int(scaler.get_scale() >= scale)
                opt.zero_grad(set_to_none=True)
                windows += 1
            if not boundary and batch != offset and (batch + 1) % 16:
                continue
            seconds = perf_counter() - start
            rate = seen_attempt / max(seconds, 1e-9)
            remain = ((epochs - epoch - 1) * len(dataset) + len(dataset) - seen) / rate
            status = {"status": "benchmarking" if benchmark_windows else "training",
                      "model": name, "host": socket.gethostname(), "epoch": epoch + 1, "epochs": epochs,
                      "batch": batch + 1, "batches": len(loader), "steps": steps, "loss": value,
                      "elapsed_seconds": elapsed_before + seconds, "estimated_remaining_seconds": remain,
                      "images_per_second": rate, **memory(cuda)}
            progress(output, status, persist=last_batch or batch == offset or (boundary and windows % 10 == 0))
            if not boundary:
                continue
            if benchmark_windows and windows >= benchmark_windows:
                return {**status, "status": "measured", "images": seen_attempt, "measurement_seconds": seconds,
                        "optimizer_windows": windows, "estimated_epoch_seconds": len(dataset) / rate,
                        "estimated_20_epochs_seconds": epochs * len(dataset) / rate}
            if not benchmark_windows and not last_batch and windows % save_every == 0:
                save(epoch, batch + 1, loss_sum, seen)
        if steps == 0:
            raise ValueError("No successful detector optimizer updates")
        history.append({"epoch": epoch + 1, "loss": loss_sum / seen, "examples": seen,
                        "successful_updates": steps, "elapsed_seconds": elapsed_before + perf_counter() - start})
        if not benchmark_windows:
            save(epoch + 1, 0, 0.0, 0, snapshot=True)
            write_json(output / "history.json", history)
    return {"epochs_completed": stop_after, "steps": steps, "history": history}


def publish_final(output, config, result):
    if result["epochs_completed"] != EPOCHS:
        return
    source = output / f"epoch-{EPOCHS:02d}.pt"
    final = output / "finetuned.pt"
    digest = manifest_digest(source)
    if final.exists():
        if manifest_digest(final) != digest:
            raise ValueError(f"Existing {final} conflicts with the epoch-20 checkpoint")
    else:
        tmp = final.with_name(".finetuned.pt.tmp")
        tmp.unlink(missing_ok=True)
        os.link(source, tmp)
        tmp.replace(final)
    history = output / "history.json"
    if not history.exists() or read_json(history) != result["history"]:
        write_json(history, result["history"])
    receipt = {"model": config["model"], "format": FORMAT, "epochs_completed": EPOCHS,
               "steps": result["steps"], "config_sha256": manifest_digest(output / "protocol.json"),
               "history_sha256": manifest_digest(history), "checkpoint_sha256": digest}
    target = output / SEAL
    if target.exists() and read_json(target) != receipt:
        raise ValueError(f"Existing completion receipt differs: {target}")
    write_json(target, receipt)
