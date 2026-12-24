# Shared paths, split, preprocessing
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- Settings (the same for every model) ----------
SEED = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"

# Prediction time = the moment of booking. Columns known only later are data leakage.
LEAKAGE_COLUMNS = {
    "reservation_status": "it is the outcome itself",
    "reservation_status_date": "date on which the outcome was recorded",
    "assigned_room_type": "the room is given at arrival",
    "required_car_parking_spaces": "recorded at arrival",
    "booking_changes": "changes happen after the booking",
    "days_in_waiting_list": "known only after the waiting ends",
    "total_of_special_requests": "requests can be added after the booking",
}

# ---------- Paths (work from any folder inside the project) ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "hotel_bookings.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEANED_DATA = PROCESSED_DIR / "hotel_bookings_cleaned.csv"
TRAIN_DATA = PROCESSED_DIR / "train.csv"
TEST_DATA = PROCESSED_DIR / "test.csv"
TRAIN_FE_DATA = PROCESSED_DIR / "train_fe.csv"
TEST_FE_DATA = PROCESSED_DIR / "test_fe.csv"
MODELS_DIR = ROOT / "notebooks" / "models" / "saved_models"
RESULTS_DIR = ROOT / "notebooks" / "models" / "results"

# Fingerprints (MD5) of the official train/test files. load_data() stops if a file differs.
CHECKSUMS = {"train.csv": "0490ecd9b26bd2471b2eca26932ecfa4", "test.csv": "6b8a8b58207dce5cef1eca82a50d5e78"}


def file_fingerprint(path):
    """MD5 of the file, with Windows line endings normalised so the value is the same on every system."""
    return hashlib.md5(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def split_data(df):
    """The one official split: stratified 80/20 with a fixed seed."""
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)


def split_features(df):
    """Return (inputs, target). Leakage columns are dropped if the table still has them."""
    X = df.drop(columns=[TARGET] + [c for c in LEAKAGE_COLUMNS if c in df.columns])
    return X, df[TARGET]


def read_data(path):
    """Read a project CSV. agent and company are ID codes, so they are read as text."""
    return pd.read_csv(path, dtype={"agent": str, "company": str})


def load_data(engineered=False):
    """Return X_train, X_test, y_train, y_test. engineered=True reads train_fe / test_fe."""
    paths = [TRAIN_FE_DATA, TEST_FE_DATA] if engineered else [TRAIN_DATA, TEST_DATA]
    if not engineered:
        for path in paths:
            if file_fingerprint(path) != CHECKSUMS[path.name]:
                raise ValueError(f"{path.name} is not the official version. Restore it from the project")
    X_train, y_train = split_features(read_data(paths[0]))
    X_test, y_test = split_features(read_data(paths[1]))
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
