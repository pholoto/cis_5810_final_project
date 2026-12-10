"""Fit and report DailyBench stacking experiments from the same frozen score matrix."""

from collections import defaultdict
import csv
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from PIL import Image, ImageDraw
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits
import torch
import xgboost

from .classical_ensemble import classifiers
from .dailybench_eval import exclusive, read_json, read_view, write_json
from .ensemble import DEFAULT_CONFIG, MetaClassifier, fit_meta, predict_meta, transform_scores, votes
from .inference import CLASSIFIERS, DETECTOR_ORDER, FEATURE_TRANSFORM, InferenceBackend, InferenceError
from .manifests import manifest_digest
from .reporting import font

PRIMARY = "svm_rbf"
BINARY_NAMES = ("Real", "AI involved")
MULTICLASS_NAMES = ("Real", "Fully generated", "AI-augmented")
MIN_SUBGROUP = 20
MULTI_FORMULATIONS = {
    "logistic_l2": "Native multinomial logistic regression, L2 and balanced class weights",
    "svm_linear": "LinearSVC one-versus-rest margins and balanced class weights",
    "svm_rbf": "SVC one-versus-one fit and voting; OVR-shaped decision scores for ranking",
    "random_forest": "Native multiclass class scores and balanced class weights",
    "xgboost": "multi:softprob, mlogloss, inverse-frequency training sample weights",
    "meta_mlp": "Three logits, weighted cross-entropy, softmax class scores",
}


def metrics(actual, predicted, ranking, class_names):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    labels = list(range(len(class_names)))
    if (actual.ndim != 1 or not len(actual) or predicted.shape != actual.shape
            or not np.isin(actual, labels).all() or not np.isin(predicted, labels).all()):
        raise ValueError("Invalid evaluation labels or class order")
    if ranking is not None:
        ranking = np.asarray(ranking)
        if ranking.shape != (len(actual), len(labels)) or not np.isfinite(ranking).all():
            raise ValueError("Invalid class-specific ranking scores")
    cm = confusion_matrix(actual, predicted, labels=labels)
    per_class = []
    for index, name in enumerate(class_names):
        correct = int(cm[index, index])
        support = int(cm[index].sum())
        called = int(cm[:, index].sum())
        precision = correct / called if called else 0.0
        recall = correct / support if support else None
        entry = {"label": index, "class": name, "support": support, "predicted_count": called,
                 "precision": precision, "recall": recall, "f1": (2 * correct / (support + called)) if support else None,
                 "ovr_auroc": None, "ovr_average_precision": None}
        if ranking is not None and 0 < support < len(actual):
            target = actual == index
            entry.update(ovr_auroc=float(roc_auc_score(target, ranking[:, index])),
                         ovr_average_precision=float(average_precision_score(target, ranking[:, index])))
        per_class.append(entry)

    def mean(key):
        defined = [item[key] for item in per_class if item[key] is not None]
        return float(np.mean(defined)) if defined else None

    result = {"count": len(actual), "accuracy": float((actual == predicted).mean()),
              "balanced_accuracy": mean("recall"), "macro_f1": mean("f1"),
              "macro_ovr_auroc": mean("ovr_auroc"), "macro_ovr_average_precision": mean("ovr_average_precision"),
              "rankable_classes": sum(entry["ovr_auroc"] is not None for entry in per_class),
              "per_class": per_class,
              "confusion_matrix": {"rows": "actual", "columns": "predicted",
                                   "class_order": list(class_names), "values": cm.tolist()}}
    if len(labels) == 2:
        result.update(auroc=per_class[1]["ovr_auroc"], average_precision=per_class[1]["ovr_average_precision"])
    return result


class MulticlassMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(),
                                          torch.nn.Linear(16, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))

    def forward(self, features):
        return self.layers(features)


def train_mlp(scores, y, multiclass):
    config = dict(DEFAULT_CONFIG)
    if not multiclass:
        model, mean, scale, history = fit_meta(scores, y, config)
        return {"state_dict": model.state_dict(), "mean": torch.from_numpy(mean),
                "scale": torch.from_numpy(scale), "config": config, "history": history}
    config.update(class_weighting="inverse-frequency weighted cross-entropy on meta-training",
                  output_logits=3)
    torch.set_num_threads(2)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    values = transform_scores(scores)
    mean = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1e-6)
    x = torch.from_numpy((values - mean) / scale)
    y = torch.tensor(y, dtype=torch.long)
    model = MulticlassMLP()
    weights = len(y) / (3 * torch.bincount(y, minlength=3))
    config["class_weights"] = weights.tolist()
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    history = []
    for epoch in range(config["epochs"]):
        order = torch.randperm(len(y))
        loss_total = 0.0
        for indices in order.split(config["batch_size"]):
            optimizer.zero_grad()
            loss = criterion(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(indices)
        history.append({"epoch": epoch + 1, "training_weighted_cross_entropy": loss_total / len(y)})
    return {"state_dict": model.state_dict(), "mean": torch.from_numpy(mean),
            "scale": torch.from_numpy(scale), "config": config, "history": history}


def fit_methods(scores, labels, multiclass):
    """Fit exclusively on the selected meta-training slice supplied by evaluate."""
    order = [0, 1, 2] if multiclass else [0, 1]
    if set(labels.tolist()) != set(order):
        raise ValueError(f"Meta-training requires every class {order}; found {sorted(set(labels.tolist()))}")
    z = transform_scores(scores)
    models = classifiers((labels != 0).astype(int) if multiclass else labels)
    weights = None
    if multiclass:
        models["xgboost"].set_params(objective="multi:softprob", num_class=3,
                                     eval_metric="mlogloss", scale_pos_weight=None)
        weights = len(labels) / (3 * np.bincount(labels, minlength=3))
    template = {"model_order": list(DETECTOR_ORDER), "class_order": order,
                "feature_transform": FEATURE_TRANSFORM}
    for name in CLASSIFIERS:
        start = perf_counter()
        if name == "meta_mlp":
            saved = train_mlp(scores, labels, multiclass)
            params = saved["config"]
        else:
            model = models[name]
            fit_options = {"sample_weight": weights[labels]} if multiclass and name == "xgboost" else {}
            model.fit(z, labels, **fit_options)
            saved = {"estimator": model}
            params = {k: repr(v) if isinstance(v, float) and not np.isfinite(v) else v
                      for k, v in model.get_params(deep=True).items()
                      if v is None or isinstance(v, (str, int, float, bool))}
            if fit_options:
                params["class_weights_from_meta_training"] = weights.tolist()
        yield name, dict(saved, **template), params, perf_counter() - start


def fitted_prediction(name, saved, scores):
    """Score reloaded native artifacts in the fixed class order."""
    order = saved["class_order"]
    if (saved["model_order"] != list(DETECTOR_ORDER) or saved["feature_transform"] != FEATURE_TRANSFORM
            or order not in ([0, 1], [0, 1, 2])):
        raise ValueError(f"{name}: incompatible estimator artifact metadata")
    multiclass = len(order) == 3
    if name == "meta_mlp":
        model = MulticlassMLP() if multiclass else MetaClassifier(len(DETECTOR_ORDER))
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        mean, scale = saved["mean"].numpy(), saved["scale"].numpy()
        if multiclass:
            x = torch.from_numpy((transform_scores(scores) - mean) / scale)
            with torch.inference_mode():
                ranking = model(x).softmax(dim=1).numpy()
            return ranking.argmax(axis=1), ranking, "uncalibrated three-class softmax"
        positive = predict_meta(model, mean, scale, scores)
        return (positive > .5).astype(int), binary_columns(positive), "uncalibrated sigmoid score"

    estimator = saved["estimator"]
    if list(estimator.classes_) != order:
        raise ValueError(f"{name}: unexpected estimator class ordering")
    z = transform_scores(scores)
    if name.startswith("svm_"):
        margins = estimator.decision_function(z)
        if multiclass:
            return estimator.predict(z), margins, "OVR-shaped decision scores"
        return (margins > 0).astype(int), np.column_stack((-margins, margins)), "signed decision margin"
    ranking = estimator.predict_proba(z)
    labels = estimator.predict(z) if multiclass else (ranking[:, 1] > .5).astype(int)
    return labels, ranking, "estimator class scores (calibration unverified)"


def binary_columns(scores):
    return np.column_stack((1 - scores, scores))


def cohort_breakdown(rows, actual, predicted, binary):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        for key in ("generator", "manipulation_type"):
            if row.get(key):
                groups[(key, row[key], row["category"])].append(index)
    result = []
    for (key, value, category), indices in sorted(groups.items()):
        support = len(indices)
        result.append({"dimension": key, "value": value, "category": category, "support": support,
                       "rate": float((actual[indices] == predicted[indices]).mean()) if support >= MIN_SUBGROUP else None,
                       "rate_definition": "binary positive detection" if binary else "multiclass correct classification"})
    return result


def overlap_audit(data, wildfc):
    """Audit only the training observations with available WildFC hash fields."""
    report = {}
    for role, filename in (("detector", "detector_train.jsonl"), ("stacking", "stacking_train.jsonl")):
        path = wildfc / "splits" / filename
        view = path if path.is_file() or role == "detector" else wildfc / "splits/stacking_evaluation.jsonl"
        if not view.is_file():
            report[role] = {"status": "unavailable", "reason": f"Missing {view.name}"}
            continue
        digest, rows = read_view(view)
        reference = [row for row in rows if row.get("training_role") == role and row.get("split") == "train"]
        if not reference:
            report[role] = {"status": "unavailable", "reason": "No rows explicitly marked as this training role"}
            continue
        entry = {"wildfc_manifest_sha256": digest, "wildfc_training_count": len(reference)}
        for key in ("sha256", "pixel_sha256"):
            hashes = {row[key] for row in reference if row.get(key)}
            entry[key] = {
                "wildfc_rows_with_hash": sum(bool(row.get(key)) for row in reference),
                "status": "unavailable" if not hashes else
                          "complete" if all(row.get(key) for row in reference) else "partial",
                "dailybench_matches": ({
                    part: [row["path"] for row in data.rows if row["partition"] == part and row[key] in hashes]
                    for part in ("meta_train", "test")} if hashes else None),
            }
        report[role] = entry
    return {"wildfc_training": report,
            "limitations": "Exact files and decoded pixels only. Unknown near-duplicates and upstream datasets."}


def confusion_figure(matrix, task, path):
    names = matrix["class_order"]
    size, left, top = 110, 165, 112
    image = Image.new("RGB", (left + size * len(names) + 30, top + size * len(names) + 44), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((18, 12), f"{task.capitalize()} · RBF SVM", font=font(22, bold=True), fill="#142334")
    draw.text((left, 48), "Predicted class", font=font(14, bold=True), fill="#142334")
    draw.text((16, top - 25), "Actual class", font=font(14, bold=True), fill="#142334")
    highest = max(max(row) for row in matrix["values"]) or 1
    for i, name in enumerate(names):
        draw.text((left + (i + .5) * size, top - 13), name, anchor="mb", font=font(13), fill="#142334")
        draw.text((left - 12, top + (i + .5) * size), name, anchor="rm", font=font(14), fill="#142334")
        for j, count in enumerate(matrix["values"][i]):
            x, y = left + j * size, top + i * size
            shade = round(245 - 126 * count / highest)
            draw.rectangle((x, y, x + size - 2, y + size - 2), fill=(shade, min(shade + 17, 250), 251))
            draw.text((x + size / 2, y + size / 2), str(count), anchor="mm",
                      font=font(25, bold=True), fill="#142334")
    image.save(path)


def evaluate(task, data, scores, provenance, output, wildfc):
    multi = task == "multiclass"
    names = MULTICLASS_NAMES if multi else BINARY_NAMES
    label = "multiclass_label" if multi else "label"
    if scores.shape != (len(data.rows), len(DETECTOR_ORDER)):
        raise ValueError("Expected the same frozen features for every Task 2 experiment")
    train = np.asarray([row["partition"] == "meta_train" for row in data.rows])
    test = np.asarray([row["partition"] == "test" for row in data.rows])
    if not (train ^ test).all() or not train.any() or not test.any():
        raise ValueError("Only the nonempty reserved stacking and held-out partitions are accepted")
    y_train = np.asarray([row[label] for row in data.rows])[train]
    heldout = [row for row in data.rows if row["partition"] == "test"]
    test_scores = scores[test]
    actual = np.asarray([row[label] for row in heldout])
    category_label = np.asarray([row["multiclass_label"] for row in heldout])

    destination = output / ("transfer_baseline" if task == "transfer" else task)
    inputs = {"task": task, "fixed_primary": PRIMARY, **provenance,
              "meta_training_count": int(train.sum()), "held_out_count": int(test.sum()),
              "training_performed": task != "transfer", "feature_transform": FEATURE_TRANSFORM,
              "implementation_sha256": manifest_digest(Path(__file__)),
              "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                           "numpy": np.__version__, "torch": str(torch.__version__)},
              "metrics": {"balanced_accuracy_and_macro_f1": "Mean for classes with test support. "
                          "Precision is zero when a class has no predictions.",
                          "ovr_ranking": "Macro mean over classes with both positive and negative test examples "
                          "and available scores; binary AUROC/AP use class 1.",
                          "subgroup_min_support": MIN_SUBGROUP}}
    if task == "transfer":
        backend = InferenceBackend(wildfc)
        if backend.protocol_sha256 != provenance["reference_protocol_sha256"]:
            raise ValueError("Transfer artifacts differ from the verified frozen detector lineage")
        inputs["overlap_audit"] = overlap_audit(data, wildfc)
        inputs["wildfc_classifier_file_sha256"] = {}
        for name in CLASSIFIERS:
            filename = "meta_classifier.pt" if name == "meta_mlp" else f"{name}.joblib"
            path = wildfc / "ensemble_8" / filename
            if path.is_file():
                inputs["wildfc_classifier_file_sha256"][name] = manifest_digest(path)
    if multi:
        inputs["formulations"] = MULTI_FORMULATIONS
    with exclusive(output / f".{task}.lock"), threadpool_limits(limits=2):
        if destination.exists():
            existing = read_json(destination / "protocol.json")
            files = {path.name: manifest_digest(path) for path in destination.iterdir()
                     if path.is_file() and path.name != "protocol.json"}
            if existing["inputs"] != inputs or existing["artifact_sha256"] != files:
                raise ValueError(f"Existing {destination} has incompatible inputs or changed artifacts")
            return read_json(destination / "metrics.json")

        with TemporaryDirectory(prefix=f".{task}-", dir=output) as directory:
            stage = Path(directory)
            results, all_predictions, parameters, unavailable = {}, {}, {}, {}

            def record(name, predictions, rank, semantics, train_time=None, infer_time=None):
                result = metrics(actual, predictions, rank, names)
                result.update(score_semantics=semantics, training_seconds=train_time, inference_seconds=infer_time,
                              subgroups=cohort_breakdown(heldout, actual, predictions, not multi))
                if not multi:
                    result["positive_detection"] = {}
                    for i in (1, 2):
                        mask = category_label == i
                        result["positive_detection"][MULTICLASS_NAMES[i]] = {
                            "support": int(mask.sum()),
                            "rate": float(np.mean(predictions[mask] == 1)) if mask.any() else None}
                results[name] = result
                all_predictions[name] = (predictions, rank)

            if task == "transfer":
                for name in CLASSIFIERS:
                    try:
                        stacker = backend._load_classifier(name)
                        if stacker.artifact_sha256 != inputs["wildfc_classifier_file_sha256"].get(name):
                            raise ValueError(f"{name}: transfer artifact changed during loading")
                        start = perf_counter()
                        p, calls, margins, semantics = stacker.predict(test_scores)
                        seconds = perf_counter() - start
                        rank = binary_columns(p) if margins is None else np.column_stack((-margins, margins))
                        record(name, calls.astype(int), rank, semantics, infer_time=seconds)
                    except (InferenceError, ValueError) as exc:
                        if name == PRIMARY:
                            raise
                        unavailable[name] = str(exc)
                write_json(stage / "overlap.json", inputs["overlap_audit"])
            else:
                for name, model, params, seconds in fit_methods(scores[train], y_train, multi):
                    parameters[name] = params
                    model["training_manifest_sha256"] = data.manifest_sha256
                    model["partition"] = "meta_train"
                    if name == "meta_mlp":
                        torch.save(model, stage / "meta_classifier.pt")
                    else:
                        joblib.dump(model, stage / f"{name}.joblib")
                    start = perf_counter()
                    predicted, rank, semantics = fitted_prediction(name, model, test_scores)
                    record(name, predicted, rank, semantics, seconds, perf_counter() - start)
                    print(f"{task}: evaluated {name} on {len(heldout)} held-out observations", flush=True)
                if not multi:
                    baseline = {name: test_scores[:, index] for index, name in enumerate(DETECTOR_ORDER)}
                    baseline.update(votes(test_scores, DETECTOR_ORDER))
                    baseline["always_ai"] = np.ones(len(actual))
                    for name, p in baseline.items():
                        record(name, (p > .5).astype(int), binary_columns(p), "fixed detector or voting score")
                majority = int(np.bincount(y_train, minlength=len(names)).argmax())
                record("training_majority", np.full(len(actual), majority), None, "hard majority class from meta-training")

            report = {"task": task, "primary": PRIMARY, "held_out_sha256": data.test_sha256,
                      "methods": results, "unavailable_methods": unavailable}
            write_json(stage / "metrics.json", report)
            summary_fields = ("count", "accuracy", "balanced_accuracy", "macro_f1", "auroc", "average_precision",
                              "macro_ovr_auroc", "macro_ovr_average_precision", "training_seconds", "inference_seconds")
            with (stage / "metrics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("method", *summary_fields, "fully_generated_detection", "augmented_detection"))
                for name, item in results.items():
                    detection = item.get("positive_detection", {})
                    writer.writerow((name, *(item.get(key) for key in summary_fields),
                                     *(detection.get(category, {}).get("rate") for category in MULTICLASS_NAMES[1:])))
            with (stage / "heldout_predictions.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("path", "sha256", "label", "multiclass_label", "method", "prediction",
                                 *(f"class_{i}_score" for i in range(len(names)))))
                for name, (calls, rank) in all_predictions.items():
                    for i, row in enumerate(heldout):
                        values = rank[i].tolist() if rank is not None else [None] * len(names)
                        writer.writerow((row["path"], row["sha256"], row["label"], row["multiclass_label"],
                                         name, int(calls[i]), *values))
            confusion_figure(results[PRIMARY]["confusion_matrix"], task, stage / "confusion_primary.png")
            write_json(stage / "protocol.json", {"inputs": inputs, "estimator_parameters": parameters,
                                                "artifact_sha256": {path.name: manifest_digest(path)
                                                                    for path in sorted(stage.iterdir())}})
            stage.rename(destination)
            return report
