"""Inspect, plan, acquire, prepare and validate the DailyBench course experiment."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import sys
from threading import Event, Lock
import warnings
import zipfile
import zlib

from PIL import Image, ImageOps
import requests

from . import dailybench_archives as archives
from .manifests import manifest_digest

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
LABELS = {"real": (0, 0), "generated": (1, 1), "augmented": (1, 2)}
DEFINITIONS = {
    "real": "Released unedited natural source image",
    "generated": "FakeBench text-to-image synthesis from the natural source caption",
    "augmented": "ManipulationBench generative inpainting, object removal or replacement",
}
PARTITIONS = {
    "detector_train": ("train", "detector", 64),
    "meta_train": ("train", "stacking", 16),
    "test": ("test", "test", 20),
}
VIEWS = {
    "all.jsonl": set(PARTITIONS),
    "detector_train.jsonl": {"detector_train"},
    "stacking_evaluation.jsonl": {"meta_train", "test"},
    "stacking_train.jsonl": {"meta_train"},
    "test.jsonl": {"test"},
}
LIMITATIONS = [
    "Custom within-DailyBench experiment using benchmark evaluation images. "
    "Official DailyBench evaluation comparisons are invalid for models trained on these images.",
    "No publisher-provided stable LAION IDs, captions, per-image provenance table or "
    "near-duplicate relationships. Cross-archive eligibility requires a byte-linked FLUX source.",
    "The paired, byte-linked intersection is a selective cohort. Generator and edit "
    "availability in this cohort differs from the full release.",
    "No perceptual near-duplicate, upstream training-data, or WildFC overlap audit.",
    "Real-anchor bytes used only as pairing evidence are discarded after hashing. "
    "Validation checks the saved evidence and rehashes every selected image.",
]
METHOD = ("One real / generated / edited trio per source, round-robin across eligible "
          "generators, favoring less-used editor/operation combinations, then greedy "
          "grouped partitioning by size and generator/edit coverage.")


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        # Flush data and metadata before publishing the file on shared storage.
        os.fsync(stream.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def log(message):
    print(message, file=sys.stderr, flush=True)


@contextmanager
def locked(data):
    data.mkdir(parents=True, exist_ok=True)
    with (data / ".prepare.lock").open("a+b") as handle:
        try:
            fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another DailyBench process owns {data / '.prepare.lock'}") from exc
        yield


def index_path(data, archive):
    return data / "inspection" / "indexes" / Path(archive).with_suffix(".json")


def member_key(row):
    return row["archive"] + ":" + row["member"]


def signature(row):
    return (row["size"], row["crc"])


def pairs(archive, rows):
    """Interpret only the paths from the pinned release's verified paired layout."""
    real, other = {}, []
    is_edit = archive.startswith("ManipulationBench/")
    random_mask = archive == "ManipulationBench/FLUX_Random.zip"
    for row in rows:
        _, label, block, name = PurePosixPath(row["member"]).parts
        stem = Path(name).stem
        kind = None
        if is_edit and label == "1_fake" and not random_mask:
            stem, _, operation = stem.partition("_")
            kind = {"Remove": "object_removal", "Replace": "object_replacement"}.get(operation)
            if kind is None:
                raise ValueError(f"{archive}: unknown edit operation in {row['member']}")
        elif random_mask and label == "1_fake":
            kind = "random_mask_inpainting"
        if not re.fullmatch(r"[0-9]{3}/[0-9]{5}", f"{block}/{stem}"):
            raise ValueError(f"{archive}: invalid release source key in {row['member']}")
        key = f"{block}/{stem}"
        entry = dict(row, archive=archive, local_source_key=key, original_label=label, operation=kind)
        if label == "0_real":
            if key in real:
                raise ValueError(f"{archive}: duplicate real source {key}")
            real[key] = entry
        else:
            other.append(entry)
    if not real or real.keys() != {row["local_source_key"] for row in other}:
        raise ValueError(f"{archive}: the observed real/derivative pairing is incomplete")
    if (not is_edit or random_mask) and len(real) != len(other):
        raise ValueError(f"{archive}: expected one-to-one real/derivative pairing")
    return real, other


def inspect_one(data, session, name, meta):
    path = index_path(data, name)
    if path.exists():
        snapshot = read(path)
        if snapshot["revision"] != archives.REVISION or snapshot["archive"] != meta or snapshot["schema"] != SCHEMA:
            raise ValueError(f"Stale ZIP index {path}; move it aside and rerun inspect")
    else:
        log(f"Inspecting central directory of {name}")
        reader, zf = archives.remote_zip(session, name, meta)
        with zf:
            rows = archives.index(name, zf)
        snapshot = {"schema": SCHEMA, "revision": archives.REVISION, "archive": meta,
                    "index_download_bytes": reader.transferred, "rows": rows}
        pairs(name, rows)
        atomic(path, encode(snapshot))
    return snapshot


def inspect(data):
    with requests.Session() as session:
        tree = archives.tree(session)
        entries = {}
        for name, meta in tree.items():
            snapshot = inspect_one(data, session, name, meta)
            rows = snapshot["rows"]
            real, other = pairs(name, rows)
            entries[name] = dict(
                meta, index_sha256=manifest_digest(index_path(data, name)),
                index_download_bytes=snapshot["index_download_bytes"],
                real=len(real), derivatives=len(other),
                operations=Counter(row["operation"] or "full_synthesis" for row in other),
                uncompressed_image_bytes=sum(row["size"] for row in rows),
            )
    inventory = {"schema": SCHEMA, "dataset": archives.DATASET, "revision": archives.REVISION,
                 "archives": entries}
    atomic(data / "inspection" / "inventory.json", encode(inventory))
    return inventory


def catalog(data, inventory):
    def load(name):
        path = index_path(data, name)
        if manifest_digest(path) != inventory["archives"][name]["index_sha256"]:
            raise ValueError(f"{path}: ZIP index fingerprint changed; rerun inspect")
        return pairs(name, read(path)["rows"])

    real, _ = load(archives.REFERENCE)
    reference = {signature(row): row for _, row in sorted(real.items(), reverse=True)}
    generated, edited = defaultdict(list), defaultdict(list)
    excluded = {}
    for name in archives.ARCHIVES:
        if name == archives.TRAIN_ARCHIVE:
            continue
        originals, derivatives = load(name)
        eligible = generated if name.startswith("FakeBench/") else edited
        excluded[name] = 0
        for row in derivatives:
            mate = originals[row["local_source_key"]]
            key = signature(mate)
            if key in reference:
                eligible[key].append((row, mate))
            else:
                excluded[name] += 1
    return reference, generated, edited, excluded


def choose_cohorts(reference, generated, edited, rng, amount):
    by_generator = defaultdict(list)
    for source in sorted(generated.keys() & edited.keys()):
        available = {}
        for row, mate in generated[source]:
            available.setdefault(row["archive"], []).append((row, mate))
        for name, choices in available.items():
            by_generator[name].append((source, rng.choice(choices)))
    queues = {}
    for name, values in sorted(by_generator.items()):
        rng.shuffle(values)
        queues[name] = deque(values)
    seen = set()
    edit_counts = Counter()
    cohorts = []
    while queues and len(cohorts) < amount:
        for name in list(queues):
            queue = queues[name]
            while queue and queue[0][0] in seen:
                queue.popleft()
            if not queue:
                del queues[name]
                continue
            source, fake = queue.popleft()
            candidates = list(edited[source])
            rng.shuffle(candidates)
            edit = min(candidates, key=lambda pair: edit_counts[pair[0]["archive"], pair[0]["operation"]])
            edit_counts[edit[0]["archive"], edit[0]["operation"]] += 1
            cohorts.append({"real": reference[source], "generated": fake[0],
                            "augmented": edit[0], "mates": [fake[1], edit[1]]})
            seen.add(source)
            if len(cohorts) == amount:
                break
    return cohorts


def requirements(cohorts):
    needed = defaultdict(dict)
    retained = set()
    for cohort in cohorts:
        real = cohort["real"]
        if real["archive"] != archives.REFERENCE or real["original_label"] != "0_real":
            raise ValueError("A planned source does not reference a natural FLUX original")
        for category, component, mate in zip(("generated", "augmented"),
                                             ("FakeBench/", "ManipulationBench/"),
                                             cohort["mates"], strict=True):
            derivative = cohort[category]
            if (not derivative["archive"].startswith(component)
                    or derivative["original_label"] != "1_fake"
                    or mate["original_label"] != "0_real"
                    or (derivative["archive"], derivative["local_source_key"])
                    != (mate["archive"], mate["local_source_key"])
                    or signature(mate) != signature(real)):
                raise ValueError(f"Invalid planned real/derivative link at {member_key(derivative)}")
        for category in LABELS:
            retained.add(member_key(cohort[category]))
        for row in [*(cohort[category] for category in LABELS), *cohort["mates"]]:
            name = row["archive"]
            if name not in archives.ARCHIVES or name == archives.TRAIN_ARCHIVE:
                raise ValueError(f"Unexpected archive in plan: {name}")
            path = archives.member_path(row["member"])
            if path.parts[:2] != (PurePosixPath(name).stem, row["original_label"]):
                raise ValueError(f"Invalid ZIP member provenance in plan: {row['member']}")
            needed[name][member_key(row)] = row
    return needed, retained


def plan(data, run, seed, target):
    path = data / "inspection" / "inventory.json"
    inventory = read(path)
    if inventory["revision"] != archives.REVISION or inventory["schema"] != SCHEMA:
        raise ValueError("Stale inventory; rerun inspect for the pinned release")
    config = {"schema": SCHEMA, "dataset": archives.DATASET, "revision": archives.REVISION,
              "seed": seed, "target_per_category": target, "inventory_sha256": manifest_digest(path)}
    plan_path = run / "plan.json"
    if plan_path.exists():
        old = read(plan_path)
        if old["config"] != config:
            raise ValueError(f"Incompatible seed, target, inventory or revision at {plan_path}; choose another --run")
        return old
    reference, generated, edited, unlinked = catalog(data, inventory)
    reserve = min(200, max(2, (target * 3 + 99) // 100))
    cohorts = choose_cohorts(reference, generated, edited, random.Random(seed), target + reserve)
    if len(cohorts) < 3:
        raise ValueError("Fewer than three verified-source candidate cohorts; cannot plan three partitions")
    needed, retained = requirements(cohorts)
    estimates = {}
    for name, rows in needed.items():
        batches = list(archives.batches(rows.values()))
        estimates[name] = {
            "members": len(rows), "range_requests": len(batches),
            "range_payload_bytes": sum(b[-1]["start"] + b[-1]["span"] - b[0]["start"] for b in batches),
            "index_payload_bytes": inventory["archives"][name]["index_download_bytes"],
            "full_zip_bytes": inventory["archives"][name]["size"],
            "archive_sha256": inventory["archives"][name]["sha256"],
            "kept_file_bytes_upper_bound": sum(row["size"] for key, row in rows.items() if key in retained),
        }
    stats = {
        "candidate_cohorts": len(cohorts), "linked_source_pool": len(generated.keys() & edited.keys()),
        "unlinked_derivatives_by_archive": unlinked,
        "official_training_images_excluded": sum(inventory["archives"][archives.TRAIN_ARCHIVE][key]
                                                 for key in ("real", "derivatives")),
        "candidate_generators": Counter(c["generated"]["archive"] for c in cohorts),
        "candidate_editors_and_operations": Counter(c["augmented"]["archive"] + ":" +
                                                    c["augmented"]["operation"] for c in cohorts),
        "archives": estimates,
        "range_download_bytes": sum(row["range_payload_bytes"] + row["index_payload_bytes"]
                                    for row in estimates.values()),
        "kept_file_bytes_upper_bound": sum(row["kept_file_bytes_upper_bound"] for row in estimates.values()),
    }
    payload = {"config": config, "cohorts": cohorts, "preview": stats}
    atomic(plan_path, encode(payload))
    return payload


def fingerprint(data):
    raw = hashlib.sha256(data).hexdigest()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format != "JPEG" or getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Expected a single JPEG image")
                if source.width * source.height > 20_000_000:
                    raise ValueError("Image exceeds 20 megapixels")
                rgb = ImageOps.exif_transpose(source).convert("RGB")
                width, height = rgb.size
                pixel = hashlib.sha256(f"{width}x{height}:RGB:".encode())
                pixel.update(rgb.tobytes())
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        return {"sha256": raw, "invalid": str(exc)}
    return {"sha256": raw, "pixel_sha256": pixel.hexdigest(), "width": width, "height": height}


def image_path(run, row):
    path = archives.member_path(row["member"])
    target = run / "extracted" / PurePosixPath(row["archive"]).parent / path
    if target.resolve() != target:
        raise ValueError(f"Symlinked DailyBench image path {target}")
    return target


def receipt_path(run, name):
    return run / "receipts" / Path(name).with_suffix(".jsonl")


def receipts(path, plan_sha, *, repair=False):
    items = {}
    if not path.exists():
        if repair:
            atomic(path, encode({"plan_sha256": plan_sha}))
            return items
        raise ValueError(f"Missing acquisition receipt {path}; run acquire")
    with path.open("r+b" if repair else "rb") as stream:
        if json.loads(stream.readline()) != {"plan_sha256": plan_sha}:
            raise ValueError(f"Incompatible acquisition receipt {path}; use a fresh --run")
        offset = stream.tell()
        for line in stream:
            if not line.endswith(b"\n"):
                if not repair:
                    raise ValueError(f"Incomplete acquisition receipt {path}; rerun acquire")
                stream.truncate(offset)
                break
            row = json.loads(line)
            key = row.pop("member_key")
            items[key] = row
            offset += len(line)
    return items


def acquired_fingerprint(path, row):
    try:
        with path.open("rb") as stream:
            data = stream.read(row["size"] + 1)
    except OSError as exc:
        raise ValueError(f"Missing or unreadable image {path}; rerun acquire") from exc
    if len(data) != row["size"] or zlib.crc32(data) != row["crc"]:
        raise ValueError(f"Wrong size or ZIP CRC for {path}; rerun acquire")
    return fingerprint(data)


def acquire_archive(run, name, rows, retained, estimate, plan_sha, local, stop, reserve):
    path = receipt_path(run, name)
    saved = receipts(path, plan_sha, repair=True)
    recovered = {}
    pending = []
    for key, row in rows.items():
        prior = saved.get(key)
        if prior is not None:
            if key not in retained or "invalid" in prior:
                continue
            try:
                destination = image_path(run, row)
                if destination.stat().st_size == row["size"] and manifest_digest(destination) == prior["sha256"]:
                    continue
            except FileNotFoundError:
                pass
        if key in retained:
            destination = image_path(run, row)
            destination.with_name(destination.name + ".tmp").unlink(missing_ok=True)
            if prior is None and destination.is_file():
                try:
                    result = acquired_fingerprint(destination, row)
                    if "invalid" not in result:
                        recovered[key] = result
                        continue
                except ValueError:
                    pass
        pending.append(row)

    if recovered:
        with path.open("ab") as ledger:
            for key, result in recovered.items():
                ledger.write(encode(dict(result, member_key=key)))
    if not pending or stop.is_set():
        return {"range_bytes": 0, "range_requests": 0, "local_zip_bytes": 0}
    log(f"Acquiring {name}: {len(pending)} pending / {len(rows)} planned members")
    with requests.Session() as session:
        if local is not None:
            reader = None
            zf = archives.local_zip(local, {"size": estimate["full_zip_bytes"],
                                            "sha256": estimate["archive_sha256"]})
        else:
            reader, zf = archives.remote_zip(session, name, {"size": estimate["full_zip_bytes"]}, reserve)
        with zf, path.open("ab") as ledger:
            count = 0
            for batch in archives.batches(pending):
                if stop.is_set():
                    break
                if reader is not None:
                    reader.prefetch(batch[0]["start"], batch[-1]["start"] + batch[-1]["span"])
                for row in batch:
                    data = archives.image_member(zf, row)
                    result = fingerprint(data)
                    key = member_key(row)
                    if key in retained and "invalid" not in result:
                        atomic(image_path(run, row), data)
                    ledger.write(encode(dict(result, member_key=key)))
                    ledger.flush()
                    count += 1
                    if count % 100 == 0:
                        log(f"{name}: {count}/{len(pending)} pending members processed")
    return {"range_bytes": reader.transferred if reader else 0,
            "range_requests": reader.requested if reader else 0,
            "local_zip_bytes": local.stat().st_size if local else 0}


def acquire(data, run, payload, budget, workers):
    needed, retained = requirements(payload["cohorts"])
    plan_sha = manifest_digest(run / "plan.json")
    estimates = payload["preview"]["archives"]
    local = {}
    for name in needed:
        path = data / "downloads" / name
        local[name] = path if path.exists() else None
    if budget < 0:
        raise ValueError("--max-download-bytes must be nonnegative")
    estimate = 0
    required = 0
    for name, members in needed.items():
        path = receipt_path(run, name)
        if local[name] is None and not path.exists():
            estimate += estimates[name]["range_payload_bytes"] + estimates[name]["index_payload_bytes"]
        for key in members.keys() & retained:
            row = members[key]
            file = image_path(run, row)
            if not file.is_file():
                required += row["size"]
    if estimate > budget and not (run / "transfer.json").exists():
        raise ValueError(f"Planned HTTP payload {estimate:,} B exceeds --max-download-bytes {budget:,} B. "
                         "Review plan or place verified whole archives in data/dailybench/downloads.")
    free = shutil.disk_usage(run).free
    if free < required:
        raise ValueError(f"Insufficient storage: {free:,} B free, up to {required:,} B for selected files")
    history = run / "transfer.json"
    previous = read(history) if history.exists() else {}
    known = dict(previous)

    stop = Event()
    budget_lock = Lock()

    def reserve(amount):
        nonlocal budget
        with budget_lock:
            if amount > budget:
                raise ValueError("Next HTTP range exceeds --max-download-bytes. Review the plan "
                                 "and resume with a sufficient budget for this invocation.")
            budget -= amount

    def work(name):
        return acquire_archive(run, name, needed[name], retained, estimates[name], plan_sha,
                               local[name], stop, reserve)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {name: pool.submit(work, name) for name in needed}
        try:
            for name, future in futures.items():
                result = future.result()
                old = known.get(name, {})
                known[name] = {
                    "range_bytes": old.get("range_bytes", 0) + result["range_bytes"],
                    "range_requests": old.get("range_requests", 0) + result["range_requests"],
                    "local_zip_bytes": max(old.get("local_zip_bytes", 0), result["local_zip_bytes"]),
                }
                atomic(history, encode(known))
        except BaseException:
            stop.set()
            for future in futures.values():
                future.cancel()
            raise
    return known


def target_sizes(total):
    sizes = {key: total * part[2] // 100 for key, part in PARTITIONS.items()}
    remainder_order = sorted(sizes, key=lambda key: -(total * PARTITIONS[key][2] % 100))
    for key in remainder_order[:total - sum(sizes.values())]:
        sizes[key] += 1
    # The smoke test and undersized cohorts still need three nonempty partitions.
    for key in sizes:
        if total >= 3 and sizes[key] == 0:
            donor = max(sizes, key=sizes.get)
            sizes[donor] -= 1
            sizes[key] += 1
    return sizes


def assign(groups, seed):
    """Allocate whole source components; first respect partition capacity when feasible."""
    total = sum(map(len, groups.values()))
    sizes = target_sizes(total)
    remaining = dict(sizes)
    strata = defaultdict(Counter)
    placed = {}
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda source: -len(groups[source]))
    totals = Counter(member["group"] for rows in groups.values() for cohort in rows for member in cohort)
    for index, group in enumerate(ordered):
        cohorts = groups[group]
        count = len(cohorts)
        distribution = Counter(row["group"] for cohort in cohorts for row in cohort)

        def cost(part):
            coverage_cost = 0
            for kind, amount in distribution.items():
                goal = sizes[part] * totals[kind] / total
                current = strata[part][kind]
                coverage_cost += amount * (2 * (current - goal) + amount) / max(goal, 1)
            return (remaining[part] < count, coverage_cost,
                    -remaining[part] / max(sizes[part], 1))

        empty = [part for part in PARTITIONS if remaining[part] == sizes[part]]
        options = empty if len(ordered) - index == len(empty) else PARTITIONS
        chosen = min(options, key=cost)
        placed[group] = chosen
        remaining[chosen] -= count
        strata[chosen].update(distribution)
    return placed


def completed_run(run, payload):
    """Reconstruct eligible rows and audited components from persistent acquisition evidence."""
    needed, retained = requirements(payload["cohorts"])
    plan_sha = manifest_digest(run / "plan.json")
    evidence = {}
    for name, members in needed.items():
        result = receipts(receipt_path(run, name), plan_sha)
        if result.keys() != members.keys():
            missing = sorted(members.keys() - result.keys())
            raise ValueError(f"Incomplete or unexpected acquisition evidence for {name}; "
                             f"{len(missing)} missing, e.g. {missing[:1]}. Rerun acquire.")
        evidence.update(result)
    expected_files = {}
    for members in needed.values():
        for key, row in members.items():
            if key in retained and "invalid" not in evidence[key]:
                expected_files[image_path(run, row)] = row["size"]
    actual_files = {path for path in (run / "extracted").rglob("*") if not path.is_dir()}
    if expected_files.keys() != actual_files:
        missing = sorted(expected_files.keys() - actual_files)[:1]
        unexpected = sorted(actual_files - expected_files.keys())[:1]
        raise ValueError(f"Acquired image set differs from the plan. Missing {missing}. "
                         f"Unexpected {unexpected}. Rerun acquire for missing images.")
    for path, size in expected_files.items():
        if path.stat().st_size != size:
            raise ValueError(f"Corrupt image or wrong file size {path}; rerun acquire")

    parent = {}
    by_hash = {key: {} for key in ("sha256", "pixel_sha256")}

    def root(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    excluded = Counter()
    valid = []
    for cohort in payload["cohorts"]:
        info = {key: evidence[member_key(cohort[key])] for key in LABELS}
        canon = info["real"]
        mates = [evidence[member_key(row)] for row in cohort["mates"]]
        if any("invalid" in item for item in [*info.values(), *mates]):
            excluded["invalid_images_in_cohort"] += 1
            continue
        if any(real["sha256"] != canon["sha256"] for real in mates):
            excluded["unverified_source_links"] += 1
            continue
        source = "dailybench/real-sha256/" + canon["sha256"]
        parent.setdefault(source, source)
        for item in info.values():
            for kind, seen in by_hash.items():
                previous = seen.setdefault(item[kind], source)
                if previous != source:
                    a, b = sorted((root(previous), root(source)))
                    parent[b] = a
        valid.append((source, cohort, info))

    observed = {key: Counter() for key in by_hash}
    pixel_labels = defaultdict(set)
    for _, _, info in valid:
        for category, item in info.items():
            for key, counts in observed.items():
                counts[item[key]] += 1
            pixel_labels[item["pixel_sha256"]].add(category)
    duplicate_counts = {key: sum(n - 1 for n in counts.values()) for key, counts in observed.items()}
    conflicts = {digest for digest, categories in pixel_labels.items() if len(categories) > 1}
    kept = set()
    groups = defaultdict(list)
    chosen_count = 0
    class_target = payload["config"]["target_per_category"]
    for source, cohort, info in valid:
        pixels = {item["pixel_sha256"] for item in info.values()}
        if pixels & conflicts:
            excluded["class_conflicts"] += 1
        elif pixels & kept:
            excluded["duplicate_pixels"] += 1
        elif chosen_count >= class_target:
            excluded["unused_reserve"] += 1
        else:
            rows = []
            group = root(source)
            for category, (label, multiclass) in LABELS.items():
                original = cohort[category]
                name = original["archive"]
                model = PurePosixPath(name).stem if category != "real" else None
                operations = original["operation"]
                source_group = (f"{category}/{model}" if model else "real/LAION-Aesthetics-V2")
                if operations:
                    source_group += f"/{operations}"
                rows.append({
                    **info[category], "dataset": archives.DATASET, "dataset_revision": archives.REVISION,
                    "category": category, "label": label, "multiclass_label": multiclass,
                    "source_id": source, "leakage_group": group, "group": source_group,
                    "generator": model, "manipulation_type": operations,
                    "original_label": original["original_label"], "archive": name,
                    "archive_member": original["member"], "local_source_key": original["local_source_key"],
                    "paired_real_member": (original["member"] if category == "real"
                                           else cohort["mates"][multiclass - 1]["member"]),
                    "source_sha256": info["real"]["sha256"], "source_pixel_sha256": info["real"]["pixel_sha256"],
                })
            groups[group].append(rows)
            kept.update(pixels)
            chosen_count += 1
    if len(groups) < 3:
        raise ValueError("Fewer than three usable independent source groups after image verification")
    placements = assign(groups, payload["config"]["seed"])
    rows = []
    for group, cohorts in groups.items():
        partition = placements[group]
        split, role, _ = PARTITIONS[partition]
        for cohort in cohorts:
            for row in cohort:
                asset = {"archive": row["archive"], "member": row["archive_member"]}
                destination = image_path(run, asset)
                path = str(destination.relative_to(ROOT))
                rows.append(dict(row, path=path, partition=partition, split=split, training_role=role))
    rows.sort(key=lambda row: (list(PARTITIONS).index(row["partition"]), row["path"]))
    stats = {
        "excluded_candidate_cohorts": dict(excluded),
        "retained_candidate_files": len(expected_files),
        "retained_candidate_bytes": sum(expected_files.values()),
        "invalid_candidate_members": sum("invalid" in row for row in evidence.values()),
        "cross_category_pixel_hashes": len(conflicts),
        "candidate_duplicates": duplicate_counts,
        "leakage_groups": len(groups),
        "largest_leakage_group_images": max(map(len, groups.values())) * 3,
    }
    return rows, stats


def distributions(rows, target):
    targets = target_sizes(target)
    result = {}
    for part in ("all", *PARTITIONS):
        subset = [row for row in rows if part == "all" or row["partition"] == part]
        category = Counter(row["category"] for row in subset)
        expected = target if part == "all" else targets[part]
        result[part] = {
            "images": len(subset), "categories": {key: category[key] for key in LABELS},
            "binary_labels": {str(key): sum(row["label"] == key for row in subset) for key in (0, 1)},
            "provenance": dict(Counter(row["group"] for row in subset)),
            "source_ids": len({row["source_id"] for row in subset}),
            "groups": len({row["leakage_group"] for row in subset}),
            "target_each_category": expected,
            "deviation_by_category": {key: category[key] - expected for key in LABELS},
        }
    return result


def views(rows):
    return {name: [row for row in rows if row["partition"] in partitions]
            for name, partitions in VIEWS.items()}


def verify_images(rows, run):
    partition_hashes = {key: {} for key in (
        "source_id", "source_sha256", "source_pixel_sha256", "leakage_group", "sha256", "pixel_sha256"
    )}
    paths = set()
    source_labels = defaultdict(set)
    total_bytes = 0
    for row in rows:
        part = row["partition"]
        split, role, _ = PARTITIONS[part]
        if ((row["label"], row["multiclass_label"]) != LABELS[row["category"]]
                or any(type(row[key]) is not int for key in ("label", "multiclass_label"))
                or (split, role) != (row["split"], row["training_role"])):
            raise ValueError(f"Invalid label or partition/role for {row['path']}")
        expected_image = image_path(run, {"archive": row["archive"], "member": row["archive_member"]})
        image = ROOT / row["path"]
        if not image.is_relative_to(run) or image != expected_image or image in paths:
            raise ValueError(f"Unexpected, duplicate or symlinked image path {image}")
        paths.add(image)
        for key, values in partition_hashes.items():
            value = row[key]
            if values.setdefault(value, part) != part:
                raise ValueError(f"Cross-partition leakage via {key}: {value}")
        category = row["category"]
        if category in source_labels[row["source_id"]]:
            raise ValueError(f"Repeated {category} observation for source {row['source_id']}")
        source_labels[row["source_id"]].add(category)
        try:
            with image.open("rb") as stream:
                raw = stream.read(archives.MAX_IMAGE + 1)
        except OSError as exc:
            raise ValueError(f"Missing or unreadable image {image}; rerun acquire") from exc
        if len(raw) > archives.MAX_IMAGE:
            raise ValueError(f"Oversized image {image}")
        found = fingerprint(raw)
        if "invalid" in found or any(row[key] != value for key, value in found.items()):
            raise ValueError(f"Corrupt image or changed fingerprint {image}; rerun acquire")
        total_bytes += len(raw)
    if any(categories != LABELS.keys() for categories in source_labels.values()):
        raise ValueError("Incomplete real/generated/augmented source trio")
    if len(partition_hashes["sha256"]) != len(rows) or len(partition_hashes["pixel_sha256"]) != len(rows):
        raise ValueError("Duplicate image in selected manifest")
    if {row["partition"] for row in rows} != set(PARTITIONS):
        raise ValueError("All three experimental partitions must be nonempty")
    return total_bytes


def jsonl(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def report_data(rows, payload, stats, byte_count, transfers, hashes):
    return {
        **payload["config"], "definitions": DEFINITIONS, "method": METHOD, "limitations": LIMITATIONS,
        "preview": payload["preview"], **stats, "counts": distributions(rows, payload["config"]["target_per_category"]),
        "manifest_sha256": hashes, "selected_image_bytes": byte_count,
        "completed_acquisition_transfer_by_archive": transfers,
        "checks": {
            "passed": ["selected images decode", "binary and multiclass label mapping", "partition and role",
                       "saved source-link evidence", "no cross-partition source/group/file/pixel overlap",
                       "no duplicate selected images", "manifest hashes and views"],
            "unavailable": ["publisher stable source IDs and near-duplicate metadata",
                            "cross-dataset training provenance"],
        },
    }


def protocol(run, payload, hashes):
    return {
        **payload["config"], "scope": "custom_course_repartition_of_benchmark_evaluation_images",
        "official_training_archive_excluded": archives.TRAIN_ARCHIVE,
        "plan_sha256": manifest_digest(run / "plan.json"), "partitions": PARTITIONS,
        "manifest_sha256": hashes, "shared_held_out_sha256": hashes["test.jsonl"],
        "reuse_for": ["Iteration 2", "Iteration 3", "Iteration 4"],
    }


def prepare(run, output, payload):
    if output.exists():
        return validate(run, output, payload)
    rows, stats = completed_run(run, payload)
    disk_bytes = verify_images(rows, run)
    pending = output.with_name("." + output.name + ".pending")
    hashes = {}
    for name, subset in views(rows).items():
        path = pending / "splits" / name
        atomic(path, b"".join(map(encode, subset)))
        hashes[name] = manifest_digest(path)
    transfers = read(run / "transfer.json")
    summary = report_data(rows, payload, stats, disk_bytes, transfers, hashes)
    atomic(pending / "dataset_summary.json", encode(summary))
    atomic(pending / "protocol.json", encode(protocol(run, payload, hashes)))
    pending.replace(output)
    return summary


def validate(run, output, payload):
    saved = read(output / "protocol.json")
    hashes = {name: manifest_digest(output / "splits" / name) for name in VIEWS}
    if encode(saved) != encode(protocol(run, payload, hashes)):
        raise ValueError("Protocol, plan or manifest SHA-256 mismatch; restore the frozen split")
    rows = jsonl(output / "splits" / "all.jsonl")
    disk_bytes = verify_images(rows, run)
    expected, stats = completed_run(run, payload)
    if rows != expected:
        raise ValueError("Selected manifest differs from the audited source/selection plan")
    for name, subset in views(rows).items():
        if jsonl(output / "splits" / name) != subset:
            raise ValueError(f"{name}: unexpected observations or ordering")
    summary = read(output / "dataset_summary.json")
    # A later idempotent acquisition can log repairs; preserve the transfer snapshot at publication.
    expected_summary = report_data(rows, payload, stats, disk_bytes,
                                   summary["completed_acquisition_transfer_by_archive"], hashes)
    if encode(summary) != encode(expected_summary):
        raise ValueError("Dataset summary disagrees with the manifests or acquisition evidence")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="inspect pinned ZIP directories only; no image payload")
    for name in ("plan", "acquire", "prepare", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--run", default="experiment", help="named run under data/ and reports/dailybench/")
        if name == "plan":
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--per-category", type=int, default=4000)
        if name == "acquire":
            command.add_argument("--use-benchmark-images-for-course-experiment", action="store_true",
                                 help="acknowledge use of official evaluation images in custom partitions")
            command.add_argument("--max-download-bytes", type=int, required=True)
            command.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    data = ROOT / "data" / "dailybench"
    try:
        if data.resolve() != data:
            raise ValueError(f"Symlinked DailyBench data directory {data}")
        with locked(data):
            if args.command == "inspect":
                result = inspect(data)
            else:
                if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.run):
                    raise ValueError("--run must be a simple name of 1–64 letters, numbers, dashes or underscores")
                run = data / "runs" / args.run
                output = ROOT / "reports" / "dailybench" / args.run
                if run.resolve() != run or output.resolve() != output:
                    raise ValueError("Use non-symlinked DailyBench run and report directories")
                if args.command == "plan":
                    if not 3 <= args.per_category <= 4000:
                        raise ValueError("--per-category must be between 3 and 4000")
                    result = plan(data, run, args.seed, args.per_category)["preview"]
                else:
                    if not (run / "plan.json").is_file():
                        raise ValueError(f"Missing plan for {args.run!r}; run inspect and plan first")
                    payload = read(run / "plan.json")
                    config = payload["config"]
                    if (config["revision"], config["schema"], config["dataset"]) != (
                            archives.REVISION, SCHEMA, archives.DATASET):
                        raise ValueError("Stale plan; choose a fresh --run and plan the pinned dataset")
                    if args.command == "acquire":
                        if not args.use_benchmark_images_for_course_experiment:
                            raise ValueError("Read DAILYBENCH.md and opt in to repartitioning with "
                                             "--use-benchmark-images-for-course-experiment")
                        result = acquire(data, run, payload, args.max_download_bytes, args.workers)
                    elif args.command == "prepare":
                        result = prepare(run, output, payload)
                    else:
                        result = validate(run, output, payload)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, requests.RequestException) as exc:
        log(f"DailyBench {args.command}: {exc}")
        return 1
    except KeyboardInterrupt:
        log("Interrupted. Run the same command again to resume.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
