import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.feature_extraction import FEATURE_NAMES
from src.prediction import predict_url


def test_prediction_uses_feature_schema_and_does_not_claim_uncalibrated_confidence():
    training = pd.DataFrame(np.zeros((2, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer()),
            ("classifier", DummyClassifier(strategy="constant", constant=0)),
        ]
    )
    pipeline.fit(training, [0, 0])
    model = {
        "pipeline": pipeline,
        "feature_names": list(FEATURE_NAMES),
        "model_name": "Test-only model",
        "model_version": "test",
        "probabilities_calibrated": False,
    }

    result = predict_url("https://example.test", model)
    assert result["prediction"] == "Safe"
    assert result["confidence"] is None
    assert list(result["features"]) == list(FEATURE_NAMES)
