"""DailyBench tests with synthetic JPEGs, ZIPs and no network or model weights."""

from collections import Counter
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from PIL import Image

from ai_detector import dailybench as db
from ai_detector import dailybench_archives as az
from ai_detector.manifests import manifest_digest

EDIT = "ManipulationBench/FLUX_Object.zip"


def jpeg(index, category):
    color = (index * 19 % 256, category * 83, index * 29 % 256)
    stream = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(stream, format="JPEG")
    return stream.getvalue()


class DailyBenchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data" / "dailybench"
        self.run = self.data / "runs" / "new"
        self.report = self.root / "reports" / "dailybench" / "new"
        for target in (patch.object(db, "ROOT", self.root),
                       patch.object(az, "ARCHIVES", (az.REFERENCE, EDIT, az.TRAIN_ARCHIVE))):
            target.start()
            self.addCleanup(target.stop)

    def fixture(self, overrides=None):
        overrides = overrides or {}
        entries = {}
        for archive in az.ARCHIVES:
            path = self.data / "downloads" / archive
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
                for index in range(9):
                    real = overrides.get((archive, index, "real"), jpeg(index, 0))
                    fake = overrides.get((archive, index, "fake"), jpeg(index, 2 if archive == EDIT else 1))
                    zf.writestr(f"{path.stem}/0_real/000/{index:05}.jpg", real)
                    suffix = "_Remove" if archive == EDIT else ""
                    zf.writestr(f"{path.stem}/1_fake/000/{index:05}{suffix}.jpg", fake)
            meta = {"size": path.stat().st_size, "sha256": manifest_digest(path)}
            with az.local_zip(path, meta) as zf:
                rows = az.index(archive, zf)
            index_file = db.index_path(self.data, archive)
            db.atomic(index_file, db.encode({"rows": rows}))
            entries[archive] = dict(meta, index_sha256=manifest_digest(index_file),
                                    index_download_bytes=144, real=9, derivatives=9)
        inventory = {"schema": db.SCHEMA, "revision": az.REVISION, "archives": entries}
        db.atomic(self.data / "inspection" / "inventory.json", db.encode(inventory))

    def build(self, count=7):
        payload = db.plan(self.data, self.run, 42, count)
        db.acquire(self.data, self.run, payload, 0, 1)
        return payload

    def test_deterministic_sampling_and_incompatible_seed_or_target(self):
        self.fixture()
        first = db.plan(self.data, self.run, 42, 5)
        same = db.plan(self.data, self.run.parent / "same", 42, 5)
        different = db.plan(self.data, self.run.parent / "different", 43, 5)
        self.assertEqual(first, same)
        self.assertNotEqual(first["cohorts"], different["cohorts"])
        for seed, target in [(43, 5), (42, 6)]:
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                db.plan(self.data, self.run, seed, target)

    def test_manifest_labels_counts_and_validation(self):
        self.fixture()
        payload = self.build()
        summary = db.prepare(self.run, self.report, payload)
        self.assertEqual(summary, db.validate(self.run, self.report, payload))
        rows = db.jsonl(self.report / "splits" / "all.jsonl")
        self.assertEqual({row["category"]: (row["label"], row["multiclass_label"]) for row in rows},
                         {"real": (0, 0), "generated": (1, 1), "augmented": (1, 2)})
        self.assertEqual(summary["counts"]["all"]["binary_labels"], {"0": 7, "1": 14})
        self.assertEqual([summary["counts"][k]["images"] for k in db.PARTITIONS], [15, 3, 3])
        self.assertEqual(len(Counter(row["source_id"] for row in rows)), 7)
        for name, digest in summary["manifest_sha256"].items():
            self.assertEqual(digest, manifest_digest(self.report / "splits" / name))
        self.assertEqual({row["training_role"] for row in db.views(rows)["detector_train.jsonl"]}, {"detector"})
        self.assertEqual({row["split"] for row in db.views(rows)["stacking_evaluation.jsonl"]}, {"train", "test"})

    def test_group_aware_partition_and_transitive_duplicate_edges(self):
        original = jpeg(1, 2)
        comment = b"\xff\xfe\x00\x05abc"
        self.fixture({(az.REFERENCE, 1, "fake"): jpeg(0, 1),
                      (EDIT, 2, "fake"): original[:2] + comment + original[2:]})
        payload = db.plan(self.data, self.run, 42, 7)
        payload["cohorts"].sort(key=lambda cohort: cohort["real"]["member"])
        db.atomic(self.run / "plan.json", db.encode(payload))
        db.acquire(self.data, self.run, payload, 0, 1)
        summary = db.prepare(self.run, self.report, payload)
        self.assertEqual(summary["candidate_duplicates"], {"sha256": 1, "pixel_sha256": 2})
        self.assertEqual(summary["excluded_candidate_cohorts"]["duplicate_pixels"], 1)
        rows = db.jsonl(self.report / "splits" / "all.jsonl")
        related = [row for row in rows if row["local_source_key"] in ("000/00000", "000/00002")]
        self.assertEqual(len(related), 6)
        self.assertEqual(len({row["leakage_group"] for row in related}), 1)
        self.assertEqual(len({row["partition"] for row in related}), 1)
        tampered = dict(related[0])
        partition = next(name for name in db.PARTITIONS if name != tampered["partition"])
        split, role, _ = db.PARTITIONS[partition]
        tampered.update(partition=partition, split=split, training_role=role)
        with self.assertRaisesRegex(ValueError, "Cross-partition leakage"):
            db.verify_images([row for row in rows if row != related[0]] + [tampered], self.run)

    def test_conflicting_and_malformed_images_excluded(self):
        self.fixture({(EDIT, 1, "fake"): b"broken jpeg",
                      (EDIT, 2, "fake"): jpeg(2, 0)})
        payload = self.build()
        summary = db.prepare(self.run, self.report, payload)
        self.assertEqual(summary["excluded_candidate_cohorts"]["invalid_images_in_cohort"], 1)
        self.assertEqual(summary["excluded_candidate_cohorts"]["class_conflicts"], 1)
        self.assertEqual(summary["invalid_candidate_members"], 1)
        self.assertEqual(summary["counts"]["all"]["categories"], {key: 7 for key in db.LABELS})

    def test_unlinked_numeric_match_is_excluded(self):
        self.fixture({(EDIT, 0, "real"): jpeg(22, 0)})
        payload = db.plan(self.data, self.run, 42, 7)
        self.assertEqual(payload["preview"]["unlinked_derivatives_by_archive"][EDIT], 1)
        self.assertEqual(payload["preview"]["linked_source_pool"], 8)
        self.assertNotIn("000/00000", {item["real"]["local_source_key"] for item in payload["cohorts"]})

    def test_rejects_bad_metadata_and_stale_fingerprint(self):
        self.fixture()
        path = db.index_path(self.data, EDIT)
        snapshot = db.read(path)
        source = next(row for row in snapshot["rows"] if "Remove" in row["member"])
        source["member"] = source["member"].replace("Remove", "Unknown")
        with self.assertRaisesRegex(ValueError, "unknown edit operation"):
            db.pairs(EDIT, snapshot["rows"])
        db.atomic(path, db.encode(snapshot))
        with self.assertRaisesRegex(ValueError, "index fingerprint changed"):
            db.plan(self.data, self.run, 42, 5)

    def test_zip_rejects_path_traversal_and_symlink(self):
        for name, mode in [("../escape.jpg", stat.S_IFREG), ("/absolute.jpg", stat.S_IFREG),
                           (r"X\..\escape.jpg", stat.S_IFREG),
                           ("FLUX/0_real/000/00000.jpg", stat.S_IFLNK)]:
            with self.subTest(name=name):
                stream = io.BytesIO()
                with zipfile.ZipFile(stream, "w") as zf:
                    item = zipfile.ZipInfo(name)
                    item.external_attr = (mode | 0o777) << 16
                    zf.writestr(item, b"x")
                with zipfile.ZipFile(stream) as zf, self.assertRaisesRegex(ValueError, "Unsafe"):
                    az.index(az.REFERENCE, zf)

    def test_range_requires_exact_partial_response_before_reading(self):
        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        response.status_code = 200
        response.headers = {}
        reader = az.RangeFile(session, az.REFERENCE, 20)
        with self.assertRaisesRegex(ValueError, "expected HTTP 206"):
            reader.prefetch(10, 20)
        response.iter_content.assert_not_called()
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 10-19/20"}
        response.iter_content.return_value = [b"0123456789"]
        reader.prefetch(10, 20)
        reader.seek(12)
        self.assertEqual(reader.read(2), b"23")

    def test_resume_after_interruption_and_partial_receipt(self):
        self.fixture()
        payload = db.plan(self.data, self.run, 42, 5)
        original = az.image_member
        calls = 0

        def interrupted(zf, row):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("simulated interrupted transfer")
            return original(zf, row)

        with patch.object(az, "image_member", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                db.acquire(self.data, self.run, payload, 0, 1)
        image = next((self.run / "extracted").rglob("*.jpg"))
        timestamp = image.stat().st_mtime_ns
        receipt = next((self.run / "receipts").rglob("*.jsonl"))
        with receipt.open("ab") as stream:
            stream.write(b'{"incomplete')
        db.acquire(self.data, self.run, payload, 0, 1)
        self.assertEqual(image.stat().st_mtime_ns, timestamp)
        db.prepare(self.run, self.report, payload)
        with patch.object(az, "local_zip", side_effect=AssertionError("no repeat archive access")):
            db.acquire(self.data, self.run, payload, 0, 1)
        db.validate(self.run, self.report, payload)

    def test_stale_receipt_and_manifest_tamper(self):
        self.fixture()
        payload = self.build()
        db.prepare(self.run, self.report, payload)
        path = self.report / "splits" / "test.jsonl"
        with path.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            db.validate(self.run, self.report, payload)
        receipt = next((self.run / "receipts").rglob("*.jsonl"))
        receipt.write_text(json.dumps({"plan_sha256": "stale"}) + "\n")
        with self.assertRaisesRegex(ValueError, "Incompatible acquisition receipt"):
            db.acquire(self.data, self.run, payload, 0, 1)

    def test_missing_and_corrupt_image_errors_and_repair(self):
        self.fixture()
        payload = self.build()
        db.prepare(self.run, self.report, payload)
        row = db.jsonl(self.report / "splits" / "all.jsonl")[0]
        image = self.root / row["path"]
        original = image.read_bytes()
        image.unlink()
        with self.assertRaisesRegex(ValueError, "Missing.*rerun acquire"):
            db.validate(self.run, self.report, payload)
        image.write_bytes(b"X" * len(original))
        with self.assertRaisesRegex(ValueError, "Corrupt image.*rerun acquire"):
            db.validate(self.run, self.report, payload)
        db.acquire(self.data, self.run, payload, 0, 1)
        self.assertEqual(original, image.read_bytes())
        db.validate(self.run, self.report, payload)

    def test_whole_archive_fingerprint_check_and_budget(self):
        self.fixture()
        payload = db.plan(self.data, self.run, 42, 5)
        path = self.data / "downloads" / EDIT
        with path.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "LFS SHA-256"):
            db.acquire(self.data, self.run, payload, 0, 1)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "exceeds --max-download-bytes"):
            db.acquire(self.data, self.run, payload, 0, 1)


if __name__ == "__main__":
    unittest.main()
