# Live inference with WildFC and DailyBench

Apply `dailybench_task4a.patch` to a clean checkout of
`674097432c5d20bf80735ccd2949fcb179a52192`. Keep the frozen DailyBench data
and the finalized Iteration 3 and 4 artifacts in their existing locations.
Use the same local weights, upstream source files, and virtual environment
used for the saved evaluations. Only load trusted local experiment artifacts.

```bash
git rev-parse HEAD
sha256sum dailybench_task4a.patch
git apply --check --whitespace=error dailybench_task4a.patch
git apply dailybench_task4a.patch
.venv/bin/python -m unittest discover -s tests -v
```

## Verify a few held-out images on the workstation

```bash
.venv/bin/python -m ai_detector.dailybench_live --device cuda --gpu-index 0 --count 2 --classifier svm_rbf
```

The command selects two fixed held-out rows ordered by image SHA-256. It checks
the eight live binary scores against the saved continuation cache and uses
each live score vector for both classifiers. It compares class predictions
and raw classifier scores with the saved held-out CSVs. It fails on class
disagreement or on errors above the existing live tolerances of 0.0001
(detectors) and 0.001 (ensemble scores or margins). The replay reads existing
artifacts and fits no models. Use the same CUDA and library environment as the
saved evaluation for the numerical check.

## Launch the demo

```bash
.venv/bin/python -m streamlit run streamlit_app.py -- --gpu-index 0
```

DailyBench multiclass and RBF SVM are the defaults. Use the configuration
selector above the existing Analyze Image and Benchmark tabs. Eight isolated
detector subprocesses use the existing allocator safeguards and run
sequentially by default. DailyBench mode or classifier changes
reuse that image's detector scores in the same Streamlit session. Individual
detector scores remain binary and classifier scores are uncalibrated.

DailyBench reads the original Task 1 split under
`reports/dailybench/experiment`. Its finalized detector registry and both
classifier reports come from `iterations_3_4` within that run. If you use
different paths, set `--dailybench-run-dir` and `--dailybench-output`. WildFC
keeps its existing experiment path and analysis interface. To start in that
mode explicitly:

```bash
.venv/bin/python -m streamlit run streamlit_app.py -- --configuration wildfc --gpu-index 0
```

The GPU lock retains the existing filename and exclusive lock behavior.
It opens the descriptor read/write, without append or truncation, for
compatibility with NFS locking. Sequential inference still waits for
other compatible GPU work holding that lock.

## Compare sequential and concurrent execution

From the existing environment on the workstation, run:

```bash
.venv/bin/python -m ai_detector.dailybench_live --device cuda --gpu-index 0 --count 2 --compare-workers
```

This runs one and two workers on the same two fixed held-out images, alternating
which configuration runs first. Pass order helps interpret filesystem-cache
effects, but neither pass guarantees cold storage. The command compares all
eight live detector scores and both RBF SVM outputs, with the same tolerances
as cached replay. It fits no models. Reported wall time includes worker
startup, lock waits, detector execution and both classifier evaluations.
Compare the measured speedup before selecting **Concurrent (2 workers)**
for a new image in Streamlit. **Sequential** is the default.

Each concurrent job has the legacy exclusive GPU lock and the continuation
trainer's host reservation. Workers inherit the descriptors and carry
independent logs and results. Each worker retains the 7.5 GB CUDA allocator
cap, giving a 15 GB allocator upper bound. Two-worker CUDA requires at least
24 GiB device capacity and checks free memory before model execution. The
host monitor admits work with at least 20 GiB available, samples worker RSS
against 8 GiB per worker and 16 GiB combined, and preserves 4 GiB of available
host memory at sample points. These are sampled safeguards, not kernel
limits. CUDA context, driver, other-user and non-allocator memory is outside
the allocator bound. Per-worker peaks are measured; concurrent aggregate
RSS is sampled, and aggregate CUDA usage is bounded only for the allocator.
NFS and model loading can erase speedup. A failed concurrent run returns no
scores. Retry with **Sequential** if admission fails or a worker runs out
of memory.
