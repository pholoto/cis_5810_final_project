# DailyBench Task 1

## Release and evaluation protocol

The public, ungated Hugging Face release `WhiteJiangzz/DailyBench` is pinned to
`e1ed6c1bf5b28ccb020eb76a04d923cd80685bd7` (October 7, 2026). Its card declares
Apache 2.0 and provides no separate per-image rights inventory. The real images
come from the UniControl subset of LAION-Aesthetics V2. The Hub can rate-limit
anonymous requests. The archive uploads ran July 27–30, and the three subsequent
commit titles record README updates. [Pinned card][card] · [Pinned tree][tree] ·
[Release history][history] · [Paper, §2 and Appendix B][paper]

The authors use FakeBench and ManipulationBench for benchmark evaluation and
publish Qwen-Image-Train as a separate binary training corpus. The release has
no official detector/stacking/test subdivision inside the two benchmark
components. This course experiment explicitly opts into repartitioning those
evaluation images, excludes the official training corpus, and reserves one
custom held-out partition for all three iterations. Any results from models
trained on these benchmark images belong to the course protocol. The full
official benchmark would overlap the course training data. [Paper, §4.1 and Tables 7–8][paper]

| ZIP under the pinned tree | Real entries | AI entries | ZIP MB |
| --- | ---: | ---: | ---: |
| FakeBench/FLUX.zip | 20,328 | 20,328 | 2,348.9 |
| FakeBench/FLUX2.zip | 12,456 | 12,456 | 1,872.1 |
| FakeBench/GPT-Image2.zip | 274 | 274 | 566.1 |
| FakeBench/NanoBanana2.zip | 245 | 245 | 57.1 |
| FakeBench/Qwen-Image-2512.zip | 20,272 | 20,272 | 5,053.9 |
| FakeBench/SD35.zip | 19,398 | 19,398 | 2,737.9 |
| FakeBench/ZImage.zip | 19,321 | 19,321 | 3,043.5 |
| ManipulationBench/FLUX2-klein.zip | 3,898 | 6,533 | 480.2 |
| ManipulationBench/FLUX_Object.zip | 4,714 | 7,740 | 553.8 |
| ManipulationBench/FLUX_Random.zip | 19,243 | 19,243 | 1,739.8 |
| ManipulationBench/GPT-Image2.zip | 259 | 438 | 734.9 |
| ManipulationBench/NanoBanana2.zip | 228 | 383 | 65.9 |
| ManipulationBench/Qwen-Image-Edit-2511.zip | 4,403 | 6,915 | 466.6 |
| ManipulationBench/Step1X-Edit-v1p2.zip | 4,351 | 7,121 | 480.4 |
| Qwen-Image_train.zip | 11,926 | 11,926 | 2,946.2 |

The pinned central directories contain 92,294 real entries and 92,294 synthetic
entries in FakeBench, 37,096 real entries and 48,373 edits in ManipulationBench,
and 23,852 images in Qwen-Image-Train. These are entry counts. Originals can
recur across ZIPs and under different identifiers. Totals for the 15 ZIPs are
23,147,236,465 compressed bytes and 23,286,634,599 bytes of uncompressed images.
The Hub API supplies archive paths, byte sizes and LFS SHA-256 values. There are
no Parquet shards, standalone provenance tables, captions or masks in the
inspected ZIPs. The ZIP indexes provide image member paths, byte sizes, CRC32
and offsets. The card and paper describe the model archive names and the
generation and editing protocols. [Pinned tree][tree] · [Paper, §2 and Appendix B][paper]

The paper establishes real/caption-derived full synthesis pairs and
real/localized generative edit relationships. Its descriptions and the pinned
central directories jointly support the observed within-archive layout
`<model>/{0_real,1_fake}/<block>/<id>.jpg`. A derivative's mate is the real
member in that ZIP with the same block and ID. The observed object-edit
suffixes `_Remove` and `_Replace` distinguish those operations. FLUX Object
uses object-mask generative inpainting, while FLUX Random uses a rectangular
random mask and has one edit per original. The FLUX archive in FakeBench is
FLUX.1, SD35 is SD3.5 Large, and FLUX2 is FLUX.2. Both components contain Nano
Banana 2 and GPT-Image 2, with different provenance in each component.
Compression, resizing, blur, conventional filtering and mixed or unrecognized
layouts supply no augmentation labels. The paper studies JPEG and blur
separately as perturbations. [Paper, §2.2–2.3 and Appendix B–C][paper]

## Sampling and leakage

The archive-local key has no published global namespace. For example, multiple
archives use `019/00082.jpg` for real entries with different lengths and CRCs.
The experiment uses real members from FakeBench FLUX as the common source
reference. A derivative qualifies when its real mate matches a reference
member by ZIP size and CRC. Acquisition decodes the reference and both archive
mates and requires their raw SHA-256 values to match before including a trio.
This also links differently numbered archive members when they share an
identical original. Unlinked derivatives and SHA mismatches are excluded. The
source ID is based on the SHA-256 of the reference. It identifies the released
source bytes, with no asserted mapping to stable LAION IDs.

The seed-42 plan round-robins across available generators and favors less-used
editing model/operation combinations. Each source contributes one real, one
fully generated and one AI-augmented image. The plan has a deterministic
reserve to cover invalid, conflicting or duplicate images. Connected components
of sources and exact or decoded-pixel duplicates are formed before splitting.
Same-category duplicates and images with conflicting category evidence cause
cohort exclusions. Pixels use EXIF-oriented RGB and the same
`<width>x<height>:RGB:` hash prefix as WildFC. A group stays intact in one
partition. Results include all sample-count and partition deviations, observed
duplicate statistics, exclusions, and source and method counts.

The default preview found 16,776 candidate source signatures with a derivative
in each component and planned 4,120 trios, including reserves. FLUX.1 contributes
3,598 candidate generations and random-mask inpainting contributes 3,383
candidate edits. Some other generator/editor counts are in the single digits.
This is the byte-linked intersection of the releases. Its source, generator,
and edit distributions reflect that restriction. The archive metadata lacks
stable source identifiers, re-encoding and perceptual-near-duplicate links,
and upstream training or WildFC overlap information. Available hashes and
known source relationships are validated. Unknown near-duplicate relationships
cannot be ruled out.

## Run on the university workstation

Run from the repository root after independently reviewing and applying the
patch. The commands use the existing Python environment and need no GPU.
Inspection reads approximately 24.9 MB of ZIP index ranges and no image data.
It caches one index per ZIP locally. The default acquisition plan estimates
938,506,479 bytes of HTTP range payload, including the ZIP indexes it reopens,
with up to 701,244,247 bytes for retained candidate images. The full plan
requests about 14,000 member ranges before retries. The plan prints sizes by
archive, with ZIP CRC for each member checked on read. Reserve at least 2 GiB
for the range-based run, including manifests, indexes, atomic temporaries and
filesystem overhead. Actual transfer can vary after retries, and stock Hub
requests can take time on a rate-limited connection.

```bash
source .venv/bin/activate
python -m ai_detector.dailybench inspect
df -h . data/dailybench
df -i . data/dailybench
python -m ai_detector.dailybench plan --run experiment --seed 42 --per-category 4000
```

First run the five-per-class smoke test. Review the preview of each acquisition
before using the flag that opts into the course experiment.

```bash
python -m ai_detector.dailybench plan --run smoke --seed 42 --per-category 5
python -m ai_detector.dailybench acquire --run smoke \
  --use-benchmark-images-for-course-experiment --max-download-bytes 30000000
python -m ai_detector.dailybench prepare --run smoke
python -m ai_detector.dailybench validate --run smoke
```

Run the full preparation after reviewing the skew and benchmark usage above.
The byte ceiling applies to the individual invocation and reserves each
requested range, including retries. The preparation output appears only after
the manifests, summary and protocol have been written completely.

```bash
python -m ai_detector.dailybench acquire --run experiment \
  --use-benchmark-images-for-course-experiment --max-download-bytes 1050000000
python -m ai_detector.dailybench prepare --run experiment
python -m ai_detector.dailybench validate --run experiment
```

After interruption repeat the same command and run name. Acquisition reuses
verified files and saved evidence and retries incomplete ranges. Use a
different run name for a different seed or target. One process holds the
POSIX lock under `data/dailybench`, including on the shared NFS mount when NFS
byte-range locking is enabled. `--workers 1` reduces concurrent archive reads.
Validation is offline and independently rereads and hashes selected JPEGs,
checks the acquired file inventory, rederives the split from the plan and
receipts, and checks manifest views and fingerprints. Use the same frozen
`protocol.json` and `splits/test.jsonl` for Iterations 2–4.

If a workstation or proxy rejects range requests, run metadata inspection on
a range-capable host and copy `data/dailybench/inspection/` to the shared
workstation. The range client aborts on an HTTP 200 response. Use a full ZIP
only for a required archive whose ranges fail. The default plan touches about
19.47 GB of whole ZIPs in total, in addition to extracted candidates. Review
the ZIP size and SHA-256 under `archives` in the preview before downloading
an archive. Repeat a failed curl command to resume its `.part` payload. For
example, the FLUX ZIP alone needs 2,348,900,543 bytes.

```bash
archive=FakeBench/FLUX.zip
rev=e1ed6c1bf5b28ccb020eb76a04d923cd80685bd7
dest="data/dailybench/downloads/$archive"
mkdir -p "$(dirname "$dest")"
curl --fail --location --continue-at - \
  "https://huggingface.co/datasets/WhiteJiangzz/DailyBench/resolve/$rev/$archive" \
  --output "$dest.part"
printf '%s  %s\n' 84d9d9d883a8b52ab70b3108e1c0b07d9ac49553e7bd421a01fc43d1ecd9d59d "$dest.part" \
  | sha256sum --check && mv "$dest.part" "$dest"
```

The acquisition command checks a local ZIP against the pinned byte length and
LFS SHA-256 before access. Supply `--max-download-bytes 0` to enforce offline
member retrieval after placing all planned ZIPs locally. Plan statistics
distinguish estimated HTTP payload, transferred payload from completed archive
passes, local ZIP sizes checked, candidate files retained for resume, and
selected bytes. Transfers from interrupted archive passes may be absent from
the measured totals.

## Manifest contract

Run reports are under `reports/dailybench/<run>/` with `protocol.json`,
`dataset_summary.json` and `splits/`. The selected subset is `all.jsonl`.
Detector training uses `detector_train.jsonl`. Stacking and held-out evaluation
use `stacking_evaluation.jsonl`, with `stacking_train.jsonl` and `test.jsonl`
also available. The repository's binary consumers read `label` and its existing
`path`, `split`, `training_role`, `sha256`, `pixel_sha256`, `group` and
`leakage_group` fields. The standalone detector fit entry point accepts
`split=train` with `training_role=detector`. The binary stacking workflow uses
`split=train` with `training_role=stacking`, and `split=test` for evaluation.
The existing WildFC top-level orchestrator resplits its input and should be
bypassed when later tasks consume these frozen views.

| Category | Binary `label` | `multiclass_label` |
| --- | ---: | ---: |
| Real | 0 | 0 |
| Fully generated | 1 | 1 |
| AI-augmented | 1 | 2 |

Every record has a repository-relative path, dimensions, pinned dataset
identity, original ZIP label/path and archive, concrete archive-local source
key, source SHA-256, paired real member, generator/editor, operation, partition
and both labels. The default targets are 2,560/640/800 images per category.
Across the full target the binary task contains 4,000 negatives and 8,000
positives. Existing Git ignore rules cover all generated data and reports.

```bash
python -m unittest discover -s tests -p 'test_dailybench.py' -v
```

[card]: https://huggingface.co/datasets/WhiteJiangzz/DailyBench/blob/e1ed6c1bf5b28ccb020eb76a04d923cd80685bd7/README.md
[tree]: https://huggingface.co/datasets/WhiteJiangzz/DailyBench/tree/e1ed6c1bf5b28ccb020eb76a04d923cd80685bd7
[history]: https://huggingface.co/datasets/WhiteJiangzz/DailyBench/commits/main
[paper]: https://arxiv.org/html/2607.24016
