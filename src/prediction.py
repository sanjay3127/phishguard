"""Model artifact loading and URL classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.feature_extraction import features_frame

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "trained_model.joblib"


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No trained model found at {path}. Train one with the instructions in README.md."
        )
    bundle = joblib.load(path)
    required = {"pipeline", "feature_names", "model_name", "model_version"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("The model artifact is incomplete or incompatible.")
    return bundle


def predict_url(url: str, model_bundle: dict[str, Any]) -> dict[str, Any]:
    expected_names = tuple(model_bundle["feature_names"])
    frame = features_frame(url)
    if tuple(frame.columns) != expected_names:
        raise ValueError("The URL feature schema does not match the trained model.")

    prediction = int(model_bundle["pipeline"].predict(frame)[0])
    if prediction not in (0, 1):
        raise ValueError("The model returned an unsupported classification.")
    result: dict[str, Any] = {
        "prediction": "Phishing" if prediction == 1 else "Safe",
        "model_name": model_bundle["model_name"],
        "model_version": model_bundle["model_version"],
        "features": frame.iloc[0].to_dict(),
        "confidence": None,
    }

    if model_bundle.get("probabilities_calibrated") and hasattr(
        model_bundle["pipeline"], "predict_proba"
    ):
        probabilities = model_bundle["pipeline"].predict_proba(frame)[0]
        classes = list(model_bundle["pipeline"].classes_)
        result["confidence"] = float(probabilities[classes.index(prediction)])
    return result
