# Model artifacts

Run the training command in the root README with licensed, real URL datasets to
generate `trained_model.joblib` and `model_metrics.json`. The model artifact is
ignored by Git until a genuine model has been trained. For Streamlit deployment,
publish the generated artifact and metrics alongside the app; do not publish the
source dataset unless its license explicitly permits redistribution.

Only load model artifacts you created or otherwise trust. Joblib uses Python
pickle internally and must not be used to load untrusted files.
