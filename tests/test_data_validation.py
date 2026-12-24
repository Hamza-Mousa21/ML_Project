"""Checks of the data files, the split and the shared preprocessing.

Run from the project folder:  python -m pytest tests -v
"""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (CLEANED_DATA, LEAKAGE_COLUMNS, SEED, TARGET, TEST_DATA, TEST_FE_DATA, TEST_SIZE,
                        TRAIN_DATA, TRAIN_FE_DATA, build_preprocessor, load_data, read_data, split_data)

ENGINEERED_COLUMNS = 21          # inputs of the engineered data (the target is extra)


@pytest.fixture(scope="module")
def cleaned():
    return read_data(CLEANED_DATA)


@pytest.fixture(scope="module")
def train():
    return read_data(TRAIN_DATA)


@pytest.fixture(scope="module")
def test():
    return read_data(TEST_DATA)


def test_split_sizes_and_balance(cleaned, train, test):
    assert len(cleaned) == 87_396
    assert (len(train), len(test)) == (69_916, 17_480)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.001            # stratified split


def test_checksums_are_the_official_ones():
    load_data()                                                               # raises if train.csv or test.csv changed


def test_only_one_price_is_empty_in_the_cleaned_data(cleaned):
    """The negative price is set to missing in the cleaning and filled after the split."""
    assert cleaned.drop(columns="adr").isna().sum().sum() == 0
    assert cleaned["adr"].isna().sum() == 1
    assert (cleaned["adr"].dropna() >= 0).all()


def test_missing_price_is_filled_with_the_training_median(cleaned, train, test):
    """The median comes from the training rows only (the test rows never help)."""
    model_data = cleaned.drop(columns=[c for c in LEAKAGE_COLUMNS if c in cleaned.columns])
    train_part, test_part = split_data(model_data)
    assert (len(train_part), len(test_part)) == (len(train), len(test))
    empty = train_part["adr"].isna().to_numpy()
    assert empty.sum() == 1 and test_part["adr"].isna().sum() == 0            # the empty price is a training row
    median = train_part["adr"].median()
    assert math.isclose(train.loc[empty, "adr"].iloc[0], median, abs_tol=1e-9)
    rebuilt = train_part.assign(adr=train_part["adr"].fillna(median)).reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt, train, check_dtype=False)          # same rows, same order, same values


def test_no_missing_values_and_valid_ranges(train, test):
    for part in (train, test):
        assert part.isna().sum().sum() == 0
        assert (part["adr"] >= 0).all()
        assert (part["adults"] + part["children"] + part["babies"] > 0).all()
        assert (part["stays_in_weekend_nights"] + part["stays_in_week_nights"] > 0).all()
        assert set(part[TARGET].unique()) == {0, 1}


def test_leakage_columns_are_not_in_the_model_files(train, test):
    for part in (train, test):
        assert not set(LEAKAGE_COLUMNS) & set(part.columns)


def test_engineered_features():
    train_fe, test_fe = read_data(TRAIN_FE_DATA), read_data(TEST_FE_DATA)
    for part in (train_fe, test_fe):
        assert part.shape[1] - 1 == ENGINEERED_COLUMNS
        assert part.isna().sum().sum() == 0
        assert (part["total_nights"] > 0).all() and (part["total_guests"] > 0).all()
        assert set(part["lead_time_group"].unique()) <= {"0-7", "8-30", "31-90", "91-180", "180+"}
        assert not {"lead_time", "adults", "children", "babies"} & set(part.columns)
    assert list(train_fe.columns) == list(test_fe.columns)
    assert (len(train_fe), len(test_fe)) == (69_916, 17_480)


def test_preprocessing_is_fitted_on_training_data_only():
    X_train, X_test, _, _ = load_data()
    prep = build_preprocessor(X_train).fit(X_train)
    assert prep.transform(X_test).shape[1] == 882                              # 24 inputs, one-hot encoded
    assert not pd.isna(prep.transform(X_test).sum())


def test_seed_and_test_size_are_the_agreed_ones():
    assert (SEED, TEST_SIZE) == (42, 0.2)
