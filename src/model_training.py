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


def load_precomputed_training_data(dataset_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Map a PhiUSIIL-style numeric table to the app's 12 live URL features."""
    data = pd.read_csv(dataset_path)
    required = {
        "length_url",
        "domain_length",
        "qty_dot_domain",
        "qty_hyphen_domain",
        "qty_dot_url",
        "qty_hyphen_url",
        "qty_underline_url",
        "qty_slash_url",
        "qty_questionmark_url",
        "qty_equal_url",
        "qty_at_url",
        "qty_and_url",
        "qty_exclamation_url",
        "qty_space_url",
        "qty_tilde_url",
        "qty_comma_url",
        "qty_plus_url",
        "qty_asterisk_url",
        "qty_hashtag_url",
        "qty_dollar_url",
        "qty_percent_url",
        "domain_in_ip",
        "qty_redirects",
        "phishing",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            "Dataset is missing required PhiUSIIL feature columns: "
            + ", ".join(sorted(missing))
        )

    data = data.drop_duplicates().copy()
    labels = pd.to_numeric(data["phishing"], errors="coerce")
    valid = labels.isin([0, 1])
    data = data.loc[valid]
    labels = labels.loc[valid].astype(np.int8)

    url_special_columns = [
        "qty_dot_url",
        "qty_hyphen_url",
        "qty_underline_url",
        "qty_slash_url",
        "qty_questionmark_url",
        "qty_equal_url",
        "qty_at_url",
        "qty_and_url",
        "qty_exclamation_url",
        "qty_space_url",
        "qty_tilde_url",
        "qty_comma_url",
        "qty_plus_url",
        "qty_asterisk_url",
        "qty_hashtag_url",
        "qty_dollar_url",
        "qty_percent_url",
    ]
    keyword_columns = [
        name
        for name in ("email_in_url", "url_shortened", "server_client_domain")
        if name in data.columns
    ]
    suspicious_keywords = pd.Series(0, index=data.index, dtype=np.int64)
    for name in keyword_columns:
        suspicious_keywords += (
            pd.to_numeric(data[name], errors="coerce").fillna(0).clip(lower=0).astype(np.int64)
        )

    dot_domain = pd.to_numeric(data["qty_dot_domain"], errors="coerce").fillna(0)
    features = pd.DataFrame(
        {
            "url_length": pd.to_numeric(data["length_url"], errors="coerce").fillna(0).astype(np.int64),
            "domain_length": pd.to_numeric(data["domain_length"], errors="coerce").fillna(0).astype(np.int64),
            "dot_count": dot_domain.astype(np.int64),
            "hyphen_count": pd.to_numeric(data["qty_hyphen_domain"], errors="coerce").fillna(0).astype(np.int64),
            "special_character_count": data[url_special_columns].sum(axis=1).astype(np.int64),
            "has_ip_address": pd.to_numeric(data["domain_in_ip"], errors="coerce").fillna(0).clip(0, 1).astype(np.int64),
            "uses_https": pd.Series(0, index=data.index, dtype=np.int64),
            "subdomain_count": (dot_domain - 1).clip(lower=0).astype(np.int64),
            "suspicious_keyword_count": suspicious_keywords.clip(lower=0).astype(np.int64),
            "has_at_symbol": pd.to_numeric(data["qty_at_url"], errors="coerce").fillna(0).clip(0, 1).astype(np.int64),
            "redirect_pattern_count": pd.to_numeric(data["qty_redirects"], errors="coerce").fillna(0).clip(lower=0).astype(np.int64),
            "has_suspicious_tld": pd.Series(0, index=data.index, dtype=np.int64),
        },
        columns=FEATURE_NAMES,
    )

    class_counts = labels.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 4:
        raise ValueError("At least four rows from each class are required.")
    return features, labels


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
    url_column: str | None = None,
    label_column: str | None = None,
    safe_label: str = "0",
    phishing_label: str = "1",
    model_path: str | Path = "models/trained_model.joblib",
    metrics_path: str | Path = "models/model_metrics.json",
) -> dict[str, Any]:
    dataset_paths = dataset_path if isinstance(dataset_path, list) else [dataset_path]
    if url_column is None or label_column is None:
        if len(dataset_paths) != 1:
            raise ValueError("Precomputed PhiUSIIL training accepts one CSV file.")
        features, target = load_precomputed_training_data(dataset_paths[0])
    else:
        features, target = load_training_data(
            dataset_paths,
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
    folds = min(3, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("The training split is too small to calibrate model probabilities.")

    estimators = {
        "Random Forest": RandomForestClassifier(
            n_estimators=40,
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
        "dataset_format": "precomputed_phiusiil_12_feature_mapping" if url_column is None else "raw_url_strings",
        "url_column": url_column,
        "label_column": label_column or "phishing",
        "duplicates_removed": int(
            len(pd.read_csv(dataset_paths[0])) - len(pd.read_csv(dataset_paths[0]).drop_duplicates())
        ) if url_column is None else 0,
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
    parser.add_argument("--url-column", help="Exact column containing full URL strings.")
    parser.add_argument("--label-column", help="Exact column containing binary labels.")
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
