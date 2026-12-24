"""Reproducible training and evaluation using real, user-supplied CSV data."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.feature_extraction import FEATURE_NAMES, extract_url_features

_SAFE_LABELS = {"safe", "legitimate", "benign", "good", "0"}
_PHISHING_LABELS = {"phishing", "phish", "malicious", "bad", "1"}


def _label_to_binary(value: Any, safe_label: str, phishing_label: str) -> int | None:
    normalized = str(value).strip().casefold()
    if normalized == phishing_label.strip().casefold() or normalized in _PHISHING_LABELS:
        return 1
    if normalized == safe_label.strip().casefold() or normalized in _SAFE_LABELS:
        return 0
    return None


def load_training_data(
    dataset_path: str | Path | list[str | Path],
    *,
    url_column: str,
    label_column: str,
    safe_label: str = "0",
    phishing_label: str = "1",
) -> tuple[pd.DataFrame, pd.Series]:
    dataset_paths = dataset_path if isinstance(dataset_path, list) else [dataset_path]
    data = pd.concat((pd.read_csv(path) for path in dataset_paths), ignore_index=True)
    missing_columns = {url_column, label_column} - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")

    rows: list[dict[str, int]] = []
    labels: list[int] = []
    for url, label in data[[url_column, label_column]].itertuples(index=False, name=None):
        if pd.isna(url) or pd.isna(label):
            continue
        binary_label = _label_to_binary(label, safe_label, phishing_label)
        if binary_label is None:
            continue
        try:
            rows.append(extract_url_features(str(url)))
            labels.append(binary_label)
        except ValueError:
            continue

    if not rows:
        raise ValueError(
            "No valid labeled HTTP(S) URLs were found. Check the URL/label columns and label values."
        )
    features = pd.DataFrame(rows, columns=FEATURE_NAMES, dtype=np.int64)
    target = pd.Series(labels, name="is_phishing", dtype=np.int8)
    class_counts = target.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 4:
        raise ValueError("At least four valid URLs from each class are required for stratified training.")
    return features, target


def _make_pipeline(estimator: Any, folds: int) -> Pipeline:
    calibrated = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42),
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", calibrated),
        ]
    )


def _evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def train_models(
    dataset_path: str | Path | list[str | Path],
    *,
    url_column: str,
    label_column: str,
    safe_label: str = "0",
    phishing_label: str = "1",
    model_path: str | Path = "models/trained_model.joblib",
    metrics_path: str | Path = "models/model_metrics.json",
) -> dict[str, Any]:
    features, target = load_training_data(
        dataset_path,
        url_column=url_column,
        label_column=label_column,
        safe_label=safe_label,
        phishing_label=phishing_label,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )
    folds = min(5, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("The training split is too small to calibrate model probabilities.")

    estimators = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
        ),
    }
    fitted: dict[str, Pipeline] = {}
    comparison: dict[str, Any] = {}
    for name, estimator in estimators.items():
        pipeline = _make_pipeline(estimator, folds)
        pipeline.fit(X_train, y_train)
        comparison[name] = _evaluate(y_test, pipeline.predict(X_test))
        fitted[name] = pipeline

    best_name = max(
        comparison,
        key=lambda name: (
            comparison[name]["recall"],
            comparison[name]["f1"],
            comparison[name]["accuracy"],
        ),
    )
    model_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bundle = {
        "pipeline": fitted[best_name],
        "feature_names": list(FEATURE_NAMES),
        "model_name": best_name,
        "model_version": model_version,
        "probabilities_calibrated": True,
        "selection_priority": ["phishing_recall", "f1", "accuracy"],
    }
    output = Path(model_path)
    metrics_output = Path(metrics_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)

    report = {
        "dataset": [Path(path).name for path in (
            dataset_path if isinstance(dataset_path, list) else [dataset_path]
        )],
        "url_column": url_column,
        "label_column": label_column,
        "rows_used": int(len(features)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class": "Phishing (label 1)",
        "best_model": best_name,
        "selection_priority": bundle["selection_priority"],
        "feature_names": list(FEATURE_NAMES),
        "models": comparison,
        "model_version": model_version,
    }
    metrics_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Local CSV path; repeat to combine datasets with the same column names.",
    )
    parser.add_argument("--url-column", required=True, help="Exact column containing full URL strings.")
    parser.add_argument("--label-column", required=True, help="Exact column containing binary labels.")
    parser.add_argument("--safe-label", default="0")
    parser.add_argument("--phishing-label", default="1")
    parser.add_argument("--model-output", default="models/trained_model.joblib")
    parser.add_argument("--metrics-output", default="models/model_metrics.json")
    args = parser.parse_args()
    report = train_models(
        args.dataset,
        url_column=args.url_column,
        label_column=args.label_column,
        safe_label=args.safe_label,
        phishing_label=args.phishing_label,
        model_path=args.model_output,
        metrics_path=args.metrics_output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
