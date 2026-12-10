"""Launch with python -m streamlit run streamlit_app.py from the repository root."""

from argparse import ArgumentParser
from pathlib import Path

import streamlit as st

from ai_detector.demo import (
    AnalysisInput, CLASSIFIER_LABELS, DETECTOR_LABELS, DemoError, DemoSession,
    MAX_UPLOAD_MIB, METRICS, load_benchmark, validate_upload,
)
from ai_detector.inference import CLASSIFIERS, DEFAULT_EXPERIMENT, InferenceBackend, InferenceError


def label(prediction):
    return "AI-generated" if prediction == 1 else "Real"


def show_inference_error(stage, error):
    detail = [line.strip() for line in str(error).splitlines() if line.strip()]
    message = detail[-1][:600] if detail else "See the workstation logs."
    st.error(f"{stage} failed. {message}")


def show_result(session, classifier, experiment):
    result = session.ensembles.get(classifier)
    if result is None:
        try:
            result = session.classify(InferenceBackend(experiment), classifier)
        except (InferenceError, DemoError, OSError) as exc:
            show_inference_error("Ensemble prediction", exc)
    if result is not None:
        st.metric("Classification", label(result.prediction), border=True)
        st.metric("Ensemble score", f"{result.score:.6f}")
        st.caption(f"{CLASSIFIER_LABELS[classifier]} · {result.score_semantics}.")
        if result.decision_margin is not None:
            st.caption(f"SVM decision margin {result.decision_margin:.6g}. A positive margin yields AI-generated.")
    duration = f"Detector inference {session.run.seconds:.2f} s"
    if result is not None:
        duration += f" · Ensemble evaluation {result.seconds:.3f} s"
    st.caption(duration)
    st.subheader("Detector results")
    st.dataframe(
        [{"Detector": DETECTOR_LABELS[item.name], "Score": item.score,
          "Classification": label(item.prediction)} for item in session.run.detectors],
        hide_index=True,
        column_config={"Score": st.column_config.ProgressColumn(
            "Score", min_value=0, max_value=1, format="%.4f"
        )},
    )


def analyze_tab(experiment, gpu_index, session):
    classifier = st.selectbox("Ensemble classifier", CLASSIFIERS, format_func=CLASSIFIER_LABELS.__getitem__)
    device = st.radio("Execution device", ("cuda", "cpu"), horizontal=True, format_func=str.upper)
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

            def progress(event):
                verb = "Running" if event.started else "Finished"
                bar.progress(event.completed / event.total,
                             text=f"{verb} {DETECTOR_LABELS[event.detector]} · {event.completed}/{event.total} complete")

            try:
                session.analyze(InferenceBackend(experiment), upload, progress)
            except (InferenceError, DemoError, OSError) as exc:
                show_inference_error("Detector inference", exc)
                st.info("Check the selected device and experiment setup, then retry Analyze Image.")
            finally:
                bar.empty()
            if session.run is not None:
                st.rerun()

        if session.run is not None:
            show_result(session, classifier, experiment)


def benchmark_tab(experiment):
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
    selected = st.selectbox("Confusion matrix method", tuple(methods), format_func=methods.__getitem__)
    record = metrics[selected]
    if all(key in record for key in ("tn", "fp", "fn", "tp")):
        st.table([
            {"Actual": "Real", "Predicted Real": record["tn"], "Predicted AI-generated": record["fp"]},
            {"Actual": "AI-generated", "Predicted Real": record["fn"], "Predicted AI-generated": record["tp"]},
        ])
    else:
        st.caption("Confusion counts are unavailable for this method.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    if args.gpu_index < 0:
        parser.error("--gpu-index must be nonnegative")
    experiment = args.experiment_dir.resolve()

    st.set_page_config(page_title="AI Image Detection", layout="wide")
    st.title("AI Image Detection")
    st.caption("CIS-5810 Computer Vision & Computational Photography Final Project")
    st.write("Classifies images as Real or AI-generated. The model uses these same two classes for every input.")

    if "wildfc_session" not in st.session_state:
        st.session_state.wildfc_session = DemoSession()
    analyze, benchmark = st.tabs(["Analyze Image", "Benchmark"])
    with analyze:
        analyze_tab(experiment, args.gpu_index, st.session_state.wildfc_session)
    with benchmark:
        benchmark_tab(experiment)


if __name__ == "__main__":
    main()
