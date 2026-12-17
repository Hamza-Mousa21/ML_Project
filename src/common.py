"""Shared code for all model notebooks: paths, data split, preprocessing, evaluation and saving.

Why one shared module?
    Coding view   : each rule is written once, so a fix reaches every model and notebooks stay short.
    Business view : models are compared on the same bookings with the same metrics, so the choice of
                    the best model rests on fair evidence.
"""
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
# SEED fixes every random choice, so a rerun gives the same split and folds.
# TEST_SIZE keeps 20% of bookings unseen for the final check.
# TARGET is what we predict: 1 = the booking was canceled.
# POST_BOOKING columns can be set or changed after the reservation is made. Using them would let the
# model "see the future": good scores in testing, poor results in real use.
SEED = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"
POST_BOOKING = ["assigned_room_type", "booking_changes", "days_in_waiting_list",
                "required_car_parking_spaces", "total_of_special_requests"]

# ---------- Paths (work from any folder inside the project) ----------
# ROOT is derived from this file's own location (src/common.py -> one level up), so no
# machine-specific path such as C:\\Users\\... appears anywhere.
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "dataset" / "hotel_bookings.csv"
TRAIN_DATA = ROOT / "dataset" / "train.csv"
TEST_DATA = ROOT / "dataset" / "test.csv"
OUTPUT_DIR = ROOT / "notebooks" / "outputs"
CLEANED_DATA = OUTPUT_DIR / "hotel_bookings_cleaned_business.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Fingerprints (MD5) of the official train/test files. If a file differs, load_data() stops,
# which prevents two members from silently reporting scores on different data.
CHECKSUMS = {"train.csv": "86cf34c52b63aba327b7707cbcef67a9", "test.csv": "f9f120fe0fabba29d95aa78b33420621"}


def file_fingerprint(path):
    """MD5 of the file, with Windows line endings normalised so the value is the same on every system."""
    return hashlib.md5(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def split_data(df):
    """The one official split: stratified 80/20 with a fixed seed.

    stratify keeps the cancellation rate equal in both parts, so the test set is representative.
    """
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)


def split_features(df):
    """Return (inputs, target), keeping only what is known when the booking is created."""
    X = df.drop(columns=[TARGET] + POST_BOOKING)
    return X, df[TARGET]


def load_data():
    """Read the committed train/test files, so everyone uses exactly the same records.

    agent and company are read as text: they are ID codes, not quantities.
    Returns X_train, X_test, y_train, y_test.
    """
    frames = []
    for path in [TRAIN_DATA, TEST_DATA]:
        if file_fingerprint(path) != CHECKSUMS[path.name]:
            raise ValueError(f"{path.name} is not the official version. Run: git pull origin main")
        frames.append(pd.read_csv(path, dtype={"agent": str, "company": str}))
    X_train, y_train = split_features(frames[0])
    X_test, y_test = split_features(frames[1])
    return X_train, X_test, y_train, y_test


def build_preprocessor(X):
    """StandardScaler for numbers, One-Hot Encoding for text columns.

    Scaling puts numbers on a comparable range, which helps linear models and SVMs.
    One-hot gives each category its own 0/1 column, so no category looks "larger" than another.
    handle_unknown="ignore" lets a new agent or country pass without an error.
    """
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([("num", StandardScaler(), numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])


def build_pipeline(model, X):
    """Preprocessing + model in one object, so fit() only ever learns from the data it is given.

    Inside cross-validation this means the encoder and scaler are refitted on each training fold.
    The saved object also accepts raw booking columns, which is what a web application sends.
    """
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])


# Accuracy  : share of all bookings predicted correctly (misleading alone: 72.5% by doing nothing)
# Precision : of the bookings flagged as cancellations, how many really canceled
# Recall    : of the real cancellations, how many were caught
# F1 / F2   : balance of precision and recall (F2 gives recall more weight)
# ROC-AUC / PR-AUC : how well bookings are ranked by risk, over all thresholds
SCORING = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1",
           "F2": make_scorer(fbeta_score, beta=2), "ROC-AUC": "roc_auc", "PR-AUC": "average_precision"}


def scores(y_true, pred, proba):
    """All metrics from the true labels, the 0/1 predictions and the cancellation probabilities."""
    return {"Accuracy": accuracy_score(y_true, pred), "Precision": precision_score(y_true, pred),
            "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "F2": fbeta_score(y_true, pred, beta=2), "ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba)}


def run_experiment(model, X_train, X_test, y_train, y_test):
    """5-fold CV on the training set, then one final fit and test evaluation.

    Use the CV scores to choose between options. The test scores are the final report:
    choosing by them would make them optimistic.
    """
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
    """Save models/<name>.joblib (full pipeline) and results/<name>.json (scores and curves).

    Every model writes the same JSON fields, so a comparison table or dashboard can read them all.
    """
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
