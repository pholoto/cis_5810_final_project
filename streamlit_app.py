"""Launch with python -m streamlit run streamlit_app.py from the repository root."""

from argparse import ArgumentParser
import sys
from pathlib import Path

import streamlit as st

from ai_detector.demo import (
    AnalysisInput, CLASSIFIER_LABELS, DETECTOR_LABELS, DemoError, DemoSession,
    MAX_UPLOAD_MIB, METRICS, load_benchmark, validate_upload,
)
from ai_detector.inference import CLASSIFIERS, DEFAULT_EXPERIMENT, InferenceBackend, InferenceError
from ai_detector.dailybench_eval import DEFAULT_RUN
from ai_detector.dailybench_live import DailyBenchLive, LABELS

CONFIGURATIONS = {
    "wildfc": "WildFC — Binary (Iteration 1)",
    "binary": "DailyBench — Binary (Iteration 3)",
    "multiclass": "DailyBench — Multiclass (Iteration 4)",
}


def label(prediction):
    return "AI-generated" if prediction == 1 else "Real"


def show_inference_error(stage, error):
    detail = [line.strip() for line in str(error).splitlines() if line.strip()]
    message = detail[-1][:600] if detail else "See the workstation logs."
    st.error(f"{stage} failed. {message}")


def show_result(session, classifier, backend, mode):
    key = classifier if mode == "wildfc" else (mode, classifier)
    result = session.ensembles.get(key)
    if result is None:
        try:
            result = session.classify(backend(), classifier, cache_key=key)
        except (InferenceError, DemoError, OSError) as exc:
            show_inference_error("Ensemble prediction", exc)
    if result is not None:
        classification = label(result.prediction) if mode == "wildfc" else LABELS[mode][result.prediction]
        st.metric("Classification", classification, border=True)
        st.caption(f"{CLASSIFIER_LABELS[classifier]} · {result.score_semantics}.")
        if mode == "wildfc":
            st.metric("Ensemble score", f"{result.score:.6f}")
            if result.decision_margin is not None:
                st.caption(f"SVM decision margin {result.decision_margin:.6g}. A positive margin yields AI-generated.")
        elif mode == "binary":
            st.metric("AI involvement score", f"{result.scores[1]:.6f}")
        else:
            st.table([{"Class": title, "Score": f"{score:.6f}"}
                      for title, score in zip(LABELS[mode], result.scores, strict=True)])
    duration = f"Detector inference {session.run.seconds:.2f} s"
    if result is not None:
        duration += f" · Ensemble evaluation {result.seconds:.3f} s"
    st.caption(duration)
    st.subheader("Detector results")
    if mode != "wildfc":
        st.caption("Individual detectors are binary. Each score measures AI involvement and is uncalibrated.")
    st.dataframe(
        [{"Detector": DETECTOR_LABELS[item.name], "Score": item.score,
          "Classification": (label(item.prediction) if mode == "wildfc"
                             else LABELS["binary"][item.prediction])} for item in session.run.detectors],
        hide_index=True,
        column_config={"Score": st.column_config.ProgressColumn(
            "Score", min_value=0, max_value=1, format="%.4f"
        )},
    )


def analyze_tab(experiment, gpu_index, session, backend, mode):
    classifier = st.selectbox("Ensemble classifier", CLASSIFIERS, format_func=CLASSIFIER_LABELS.__getitem__)
    device = st.radio("Execution device", ("cuda", "cpu"), horizontal=True, format_func=str.upper)
    workers = st.radio("Detector execution", (1, 2), horizontal=True,
                       format_func={1: "Sequential", 2: "Concurrent (2 workers)"}.__getitem__)
    uploaded = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "webp"], max_upload_size=MAX_UPLOAD_MIB,
        help="Single JPEG, PNG or WebP. Up to 6,000 pixels per side and 16 megapixels.",
    )
    upload = None
    if uploaded is not None:
        try:
            upload = validate_upload(uploaded.getvalue())
        except DemoError as exc:
            st.error(str(exc))
    session.select(None if upload is None else AnalysisInput(
        upload.sha256, device, gpu_index if device == "cuda" else None, experiment,
    ))

    preview, results = st.columns((2, 3), gap="large")
    with preview:
        if upload is not None:
            st.subheader("Image preview")
            st.image(upload.preview, caption=f"{upload.size[0]:,} × {upload.size[1]:,} pixels")

    with results:
        requested = st.button("Analyze Image", type="primary", disabled=not session.can_analyze)
        if requested and session.can_analyze:
            bar = st.progress(0, text="Preparing detector inference…")

            active = set()

            def progress(event):
                if event.started:
                    active.add(event.detector)
                else:
                    active.discard(event.detector)
                names = ", ".join(DETECTOR_LABELS[name] for name in sorted(active))
                detail = f"Running {names}" if names else f"Finished {DETECTOR_LABELS[event.detector]}"
                bar.progress(event.completed / event.total,
                             text=f"{detail} · {event.completed}/{event.total} complete")

            try:
                session.analyze(backend(), upload, progress, workers=workers)
            except (InferenceError, DemoError, OSError) as exc:
                show_inference_error("Detector inference", exc)
                st.info("Check the selected device and experiment setup, then retry Analyze Image.")
            finally:
                bar.empty()
            if session.run is not None:
                st.rerun()

        if session.run is not None:
            show_result(session, classifier, backend, mode)
    return classifier


def benchmark_tab(experiment, classifier="svm_rbf"):
    st.subheader("WildFC held-out benchmark")
    try:
        count, metrics = load_benchmark(experiment)
    except DemoError as exc:
        st.warning(str(exc))
        return
    st.caption(f"{count:,} held-out observations. These metrics summarize benchmark performance across images.")
    columns = {label: st.column_config.NumberColumn(label, format="percent") for label in METRICS.values()}
    for heading, names in (("Ensemble classifiers", CLASSIFIER_LABELS), ("Individual detectors", DETECTOR_LABELS)):
        st.markdown(f"#### {heading}")
        st.dataframe(
            [{"Method": title, **{label: metrics[name][field] for field, label in METRICS.items()}}
             for name, title in names.items()],
            hide_index=True,
            column_config=columns,
        )

    methods = {**CLASSIFIER_LABELS, **DETECTOR_LABELS}
    selected = st.selectbox("Confusion matrix method", tuple(methods), index=tuple(methods).index(classifier),
                            format_func=methods.__getitem__)
    record = metrics[selected]
    if all(key in record for key in ("tn", "fp", "fn", "tp")):
        st.table([
            {"Actual": "Real", "Predicted Real": record["tn"], "Predicted AI-generated": record["fp"]},
            {"Actual": "AI-generated", "Predicted Real": record["fn"], "Predicted AI-generated": record["tp"]},
        ])
    else:
        st.caption("Confusion counts are unavailable for this method.")


def dailybench_benchmark(backend, mode):
    st.subheader(f"{CONFIGURATIONS[mode]} held-out benchmark")
    try:
        count, methods = backend().benchmark()
    except (InferenceError, OSError, ValueError, TypeError, KeyError) as exc:
        st.warning(f"Cannot display the saved DailyBench benchmark. {exc}")
        return
    st.caption(f"{count:,} held-out observations")
    fields = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro F1"}
    fields.update({"auroc": "ROC AUC", "average_precision": "Average precision"} if mode == "binary"
                  else {"macro_ovr_auroc": "Macro OvR ROC AUC", "macro_ovr_average_precision": "Macro OvR average precision"})
    baselines = {"majority_vote_8": "Majority vote (8 detectors)",
                 "family_vote_6": "Family vote (6 families)",
                 "mean_score_8": "Mean score (8 detectors)",
                 "always_ai": "Always AI involved",
                 "training_majority": "Training majority class"}
    groups = [("Ensemble classifiers", CLASSIFIER_LABELS)]
    if mode == "binary":
        groups.append(("Individual detectors", DETECTOR_LABELS))
    else:
        st.caption("Individual detectors are binary; only the ensemble predicts three classes.")
    groups.append(("Baselines", baselines))
    available = {}
    for heading, labels in groups:
        rows = []
        for name, title in labels.items():
            if name not in methods:
                continue
            available[name] = title
            rows.append({"Method": title, **{title: methods[name].get(key) for key, title in fields.items()}})
        if rows:
            st.subheader(heading)
            st.dataframe(rows, hide_index=True,
                         column_config={title: st.column_config.NumberColumn(title, format="percent")
                                        for title in fields.values()})
    if not available:
        st.warning("No benchmark methods are available.")
        return
    st.subheader("Confusion matrix")
    selected = st.selectbox("Confusion matrix method", tuple(available),
                            index=tuple(available).index("svm_rbf") if "svm_rbf" in available else 0,
                            format_func=available.__getitem__, key=f"dailybench_confusion_{mode}")
    try:
        matrix = methods[selected]["confusion_matrix"]
        classes = LABELS[mode]
        values = matrix["values"]
        expected = ["Real", "AI involved"] if mode == "binary" else ["Real", "Fully generated", "AI-augmented"]
        if (matrix["rows"] != "actual" or matrix["columns"] != "predicted"
                or matrix["class_order"] != expected or len(values) != len(classes)
                or any(len(row) != len(classes) for row in values)
                or any(type(n) is not int or n < 0 for row in values for n in row)
                or sum(map(sum, values)) != count):
            raise ValueError("Unexpected confusion matrix metadata or counts")
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f"Cannot display the saved confusion matrix. {exc}")
        return
    st.table([{"Actual": title, **{f"Predicted {predicted}": value
                                  for predicted, value in zip(classes, row, strict=True)}}
              for title, row in zip(classes, values, strict=True)])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--dailybench-run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--dailybench-output", type=Path)
    parser.add_argument("--configuration", choices=CONFIGURATIONS,
                        help="Initial mode. An explicit legacy --experiment-dir defaults to WildFC.")
    args = parser.parse_args()
    if args.gpu_index < 0:
        parser.error("--gpu-index must be nonnegative")
    experiment = args.experiment_dir.resolve()

    st.set_page_config(page_title="AI Image Detection", layout="wide")
    st.title("AI Image Detection")
    st.caption("CIS-5810 Computer Vision & Computational Photography Final Project")
    explicit_wildfc = any(arg == "--experiment-dir" or arg.startswith("--experiment-dir=")
                          for arg in sys.argv[1:])
    default = args.configuration or ("wildfc" if explicit_wildfc else "multiclass")
    mode = st.segmented_control("Configuration", tuple(CONFIGURATIONS), default=default,
                                format_func=CONFIGURATIONS.__getitem__, required=True)
    if mode == "wildfc":
        root = experiment
        def backend():
            return InferenceBackend(root)
        session_key = "wildfc_session"
    else:
        run_dir = args.dailybench_run_dir.resolve()
        root = (args.dailybench_output or run_dir / "iterations_3_4").resolve()
        def backend():
            return DailyBenchLive(root, run_dir, mode)
        session_key = "dailybench_session"

    if session_key not in st.session_state:
        st.session_state[session_key] = DemoSession()
    analyze, benchmark = st.tabs(["Analyze Image", "Benchmark"])
    with analyze:
        classifier = analyze_tab(root, args.gpu_index, st.session_state[session_key], backend, mode)
    with benchmark:
        if mode == "wildfc":
            benchmark_tab(experiment, classifier)
        else:
            dailybench_benchmark(backend, mode)


if __name__ == "__main__":
    main()
