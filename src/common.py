"""Shared code for all team notebooks: paths, data split, preprocessing and evaluation."""
import hashlib
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             make_scorer, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- Settings (do not change without telling the team) ----------
SEED = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"
POST_BOOKING = ["assigned_room_type", "booking_changes", "days_in_waiting_list",
                "required_car_parking_spaces", "total_of_special_requests"]

# ---------- Paths (work from any folder inside the project) ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "dataset" / "hotel_bookings.csv"
TRAIN_DATA = ROOT / "dataset" / "train.csv"
TEST_DATA = ROOT / "dataset" / "test.csv"
OUTPUT_DIR = ROOT / "notebooks" / "outputs"
CLEANED_DATA = OUTPUT_DIR / "hotel_bookings_cleaned_business.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Fingerprints of the official train/test files (line endings ignored)
CHECKSUMS = {"train.csv": "ea400aa166cf126fde2575eaf4a3b5b8", "test.csv": "87e3fd115b2169d637e9ae258981a67d"}


def file_fingerprint(path):
    return hashlib.md5(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def split_data(df):
    """The one official split: stratified 80/20 with a fixed seed."""
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)


def split_features(df):
    """Keep only what is known when the booking is created."""
    X = df.drop(columns=[TARGET] + POST_BOOKING)
    return X, df[TARGET]


def load_data():
    """Read the committed train/test files, so everyone uses exactly the same records."""
    frames = []
    for path in [TRAIN_DATA, TEST_DATA]:
        if file_fingerprint(path) != CHECKSUMS[path.name]:
            raise ValueError(f"{path.name} is not the official version. Run: git pull origin main")
        frames.append(pd.read_csv(path, dtype={"agent": str, "company": str}))
    X_train, y_train = split_features(frames[0])
    X_test, y_test = split_features(frames[1])
    return X_train, X_test, y_train, y_test


def build_preprocessor(X):
    """StandardScaler for numbers, One-Hot Encoding for text columns."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([("num", StandardScaler(), numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])


def build_pipeline(model, X):
    """Preprocessing + model in one object, so fit() only ever learns from the data it is given."""
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])


SCORING = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1",
           "F2": make_scorer(fbeta_score, beta=2), "ROC-AUC": "roc_auc", "PR-AUC": "average_precision"}


def scores(y_true, pred, proba):
    return {"Accuracy": accuracy_score(y_true, pred), "Precision": precision_score(y_true, pred),
            "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "F2": fbeta_score(y_true, pred, beta=2), "ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba)}


def run_experiment(model, X_train, X_test, y_train, y_test):
    """5-fold CV on the training set, then one final fit and test evaluation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    res = cross_validate(build_pipeline(model, X_train), X_train, y_train, cv=cv, scoring=SCORING)
    folds = pd.DataFrame({m: res[f"test_{m}"] for m in SCORING}, index=[f"Fold {i}" for i in range(1, 6)])

    pipeline = build_pipeline(model, X_train)
    start = time.time()
    pipeline.fit(X_train, y_train)
    seconds = time.time() - start

    pred, proba = pipeline.predict(X_test), pipeline.predict_proba(X_test)[:, 1]
    train_scores = scores(y_train, pipeline.predict(X_train), pipeline.predict_proba(X_train)[:, 1])
    return {"model": pipeline, "seconds": seconds, "pred": pred, "proba": proba, "folds": folds,
            "features": list(X_train.columns), "train": train_scores,
            "test": scores(y_test, pred, proba), "cm": confusion_matrix(y_test, pred)}


def save_results(r, name, title, y_test):
    """Save models/<name>.joblib and results/<name>.json."""
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump(r["model"], MODELS_DIR / f"{name}.joblib")
    fpr, tpr, _ = roc_curve(y_test, r["proba"])
    prec, rec, _ = precision_recall_curve(y_test, r["proba"])
    t, f = r["test"], r["folds"]
    out = {"model_name": title, "dataset_version": "train_test_80_20_seed42", "features": r["features"],
           "cv_accuracy_mean": f["Accuracy"].mean(), "cv_accuracy_std": f["Accuracy"].std(ddof=0),
           "cv_f1_mean": f["F1"].mean(), "cv_f1_std": f["F1"].std(ddof=0), "best_parameters": None,
           "test_accuracy": t["Accuracy"], "test_precision": t["Precision"], "test_recall": t["Recall"],
           "test_f1": t["F1"], "test_f2": t["F2"], "roc_auc": t["ROC-AUC"], "pr_auc": t["PR-AUC"],
           "confusion_matrix": r["cm"].tolist(), "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
           "precision_recall_curve": {"precision": prec.tolist(), "recall": rec.tolist()},
           "training_time_seconds": r["seconds"]}
    with open(RESULTS_DIR / f"{name}.json", "w") as fh:
        json.dump(out, fh)
    print(f"Saved models/{name}.joblib and results/{name}.json")
