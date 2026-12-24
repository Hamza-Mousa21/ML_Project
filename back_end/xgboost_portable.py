"""Portable inference export of the existing weighted XGBoost pipeline."""
from hashlib import sha256
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ARTIFACTS = Path(__file__).resolve().parent / "model_artifacts"
SOURCE_SHA256 = "6ca3dc1215da51174238b4c13626199abf62976a106addf69a017805eee5e636"
FILES = {
    "xgboost_class_weight.ubj": "36eb107fba83b0435d0aaed4ece5e5053c915a60fb3863ba917b446eaf52c7cd",
    "xgboost_preprocessor.joblib": "4d6da3246b7ee07783a4a32c7db81121032df9e2f168ab3fa69a4b2238acf4da",
}

def load_portable(original_path):
    if sha256(original_path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Portable XGBoost export does not match the current team artifact.")
    for name, expected in FILES.items():
        if sha256((ARTIFACTS / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Portable XGBoost checksum mismatch: {name}")
    prep = joblib.load(ARTIFACTS / "xgboost_preprocessor.joblib")
    model = XGBClassifier(n_jobs=1)
    model.load_model(ARTIFACTS / "xgboost_class_weight.ubj")
    return Pipeline([("prep", prep), ("model", model)])
