"""Bounded ZIP index inspection and member access for the pinned DailyBench release."""

import hashlib
import os
from pathlib import PurePosixPath
import stat
import time
from urllib.parse import quote
import zipfile

import requests

DATASET = "WhiteJiangzz/DailyBench"
REVISION = "e1ed6c1bf5b28ccb020eb76a04d923cd80685bd7"
HUB = "https://huggingface.co"
MAX_RANGE = 16 * 1024**2
MAX_IMAGE = 16 * 1024**2

FAKE = ("FLUX", "FLUX2", "GPT-Image2", "NanoBanana2", "Qwen-Image-2512", "SD35", "ZImage")
EDIT = ("FLUX2-klein", "FLUX_Object", "FLUX_Random", "GPT-Image2", "NanoBanana2",
        "Qwen-Image-Edit-2511", "Step1X-Edit-v1p2")
TRAIN_ARCHIVE = "Qwen-Image_train.zip"
REFERENCE = "FakeBench/FLUX.zip"
ARCHIVES = tuple(f"FakeBench/{name}.zip" for name in FAKE) + tuple(
    f"ManipulationBench/{name}.zip" for name in EDIT
) + (TRAIN_ARCHIVE,)


def tree(session):
    url = f"{HUB}/api/datasets/{DATASET}/tree/{REVISION}"
    with session.get(url, params={"recursive": "true"}, timeout=30) as response:
        response.raise_for_status()
        entries = response.json()
    result = {}
    for entry in entries:
        path = entry["path"]
        if path in ARCHIVES:
            size = entry["size"]
            sha = entry["lfs"]["oid"]
            if size <= 0 or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError(f"Invalid Hub size or LFS SHA-256 for {path}")
            result[path] = {"size": size, "sha256": sha}
    if sorted(result) != sorted(ARCHIVES):
        raise ValueError("Pinned Hub tree does not contain the expected DailyBench archive set")
    return result


class RangeFile:
    """Read a ZIP using validated single byte ranges with a one-window cache."""

    def __init__(self, session, archive, size, reserve=None):
        self.session = session
        self.archive = archive
        self.url = f"{HUB}/datasets/{DATASET}/resolve/{REVISION}/{quote(archive)}"
        self.size = size
        self.position = 0
        self.start = 0
        self.window = b""
        self.transferred = 0
        self.requested = 0
        self.reserve = reserve

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        position = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}
        self.position = position[whence] + offset
        if self.position < 0:
            raise OSError("Negative ZIP seek")
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        start = self.position
        end = min(self.size, self.size if size < 0 else start + size)
        if end <= start:
            return b""
        self.prefetch(start, end)
        self.position = end
        return self.window[start - self.start : end - self.start]

    def prefetch(self, start, end):
        if self.start <= start < end <= self.start + len(self.window):
            return
        if not 0 <= start < end <= self.size or end - start > MAX_RANGE:
            raise ValueError(f"{self.archive}: ZIP range outside limits ({start}:{end})")
        headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
        expected = f"bytes {start}-{end - 1}/{self.size}"
        for attempt in range(3):
            if self.reserve is not None:
                self.reserve(end - start)
            self.requested += 1
            try:
                with self.session.get(self.url, headers=headers, stream=True,
                                      timeout=(15, 45)) as response:
                    if response.status_code in (429, 500, 502, 503, 504):
                        if attempt < 2:
                            delay = response.headers.get("Retry-After", "")
                            time.sleep(min(int(delay), 30) if delay.isdecimal() else 2**attempt)
                            continue
                        raise ValueError(f"{self.archive}: Hub returned HTTP {response.status_code}; retry later")
                    if (response.status_code != 206
                            or response.headers.get("Content-Range") != expected
                            or response.headers.get("Content-Encoding", "identity") != "identity"):
                        raise ValueError(
                            f"{self.archive}: expected HTTP 206 and {expected}; got HTTP "
                            f"{response.status_code} / {response.headers.get('Content-Range')}. "
                            "Check Hub access or use a verified local ZIP (see DAILYBENCH.md)."
                        )
                    data = bytearray()
                    for block in response.iter_content(chunk_size=256 * 1024):
                        self.transferred += len(block)
                        data.extend(block)
                        if len(data) > end - start:
                            raise ValueError(f"{self.archive}: server exceeded requested ZIP range")
                    if len(data) == end - start:
                        self.start, self.window = start, bytes(data)
                        return
            except (requests.RequestException, OSError) as exc:
                if attempt == 2:
                    raise ValueError(f"{self.archive}: range download failed; rerun to resume") from exc
        raise ValueError(f"{self.archive}: incomplete HTTP range {expected}; rerun to resume")


def remote_zip(session, archive, metadata, reserve=None):
    reader = RangeFile(session, archive, metadata["size"], reserve)
    reader.prefetch(max(0, reader.size - 66_000), reader.size)
    return reader, zipfile.ZipFile(reader)


def local_zip(path, metadata):
    with path.open("rb") as stream:
        if (path.stat().st_size != metadata["size"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]):
            raise ValueError(f"{path}: ZIP size or LFS SHA-256 differs from pinned metadata; "
                             "replace the corrupt archive before retrying")
    return zipfile.ZipFile(path)


def member_path(name):
    parts = name.rstrip("/").split("/")
    if (name.startswith("/") or "\\" in name or ":" in name or "\x00" in name
            or any(part in ("", ".", "..") for part in parts)):
        raise ValueError(f"Unsafe ZIP member {name!r}")
    return PurePosixPath(*parts)


def checked_info(info):
    path = member_path(info.orig_filename)
    kind = stat.S_IFMT(info.external_attr >> 16)
    if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or (kind == stat.S_IFDIR and not info.is_dir()):
        raise ValueError(f"Unsafe ZIP member type: {info.orig_filename!r}")
    if not info.is_dir() and (info.flag_bits & 1 or not 0 < info.file_size <= MAX_IMAGE):
        raise ValueError(f"Encrypted, empty or oversized ZIP member: {info.orig_filename!r}")
    return path


def index(archive, zf):
    """Return central-directory evidence; use full paths only as member identifiers."""
    root = PurePosixPath(archive).stem
    end = zf.start_dir
    rows = []
    seen = set()
    for info in sorted(zf.infolist(), key=lambda value: value.header_offset, reverse=True):
        path = checked_info(info)
        start = info.header_offset
        if not 0 <= start < end or start + info.compress_size + 30 > end:
            raise ValueError(f"{archive}: bad ZIP member offsets for {info.filename}")
        span, end = end - start, start
        if info.is_dir():
            continue
        if (len(path.parts) != 4 or path.parts[0] != root or
                path.parts[1] not in ("0_real", "1_fake") or path.suffix != ".jpg"):
            raise ValueError(f"{archive}: unrecognized release layout at {info.filename}")
        if info.filename in seen or span > MAX_RANGE:
            raise ValueError(f"{archive}: duplicate name or oversized span at {info.filename}")
        seen.add(info.filename)
        rows.append({"member": info.filename, "size": info.file_size, "crc": info.CRC,
                     "start": start, "span": span})
    return sorted(rows, key=lambda row: row["member"])


def batches(members):
    """Coalesce nearby member ranges without retaining whole archives."""
    batch = []
    for row in sorted(members, key=lambda value: value["start"]):
        end = row["start"] + row["span"]
        if batch and (row["start"] > batch[-1]["start"] + batch[-1]["span"] + 4096
                      or end - batch[0]["start"] > MAX_RANGE):
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def image_member(zf, row):
    name = row["member"]
    info = zf.getinfo(name)
    checked_info(info)
    if (info.file_size, info.CRC, info.header_offset) != (row["size"], row["crc"], row["start"]):
        raise ValueError(f"ZIP index changed for {name}")
    with zf.open(info) as source:
        data = source.read(info.file_size + 1)  # zipfile checks CRC at EOF
    if len(data) != info.file_size:
        raise ValueError(f"Truncated ZIP member: {name}")
    return data
