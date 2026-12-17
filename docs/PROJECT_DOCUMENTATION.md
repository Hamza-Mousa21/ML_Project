# Hotel Booking Cancellation Prediction: Project Documentation

This document records the shared data work, the shared code, and the Logistic Regression and XGBoost models. Each decision is explained from the coding side and from the business side.

## 1. Business problem

**Question:** at the moment a reservation is made, how likely is it to be canceled?

**Why it matters:** a canceled booking can leave a room unsold, lose revenue and disturb staffing. A risk score at booking time lets the hotel choose an action early: a confirmation reminder, a deposit request, closer follow-up or careful overbooking.

| Item | Decision |
|---|---|
| Learning type | Supervised learning on historical bookings |
| Task | Binary classification |
| Target | `is_canceled` (1 = canceled, 0 = not canceled) |
| Prediction moment | When the booking is created |
| Main metric | F1 of the canceled class, read together with recall, precision and ROC-AUC |

**Why not accuracy alone?** 72.5% of bookings are not canceled. A model that never predicts a cancellation scores 72.5% accuracy and catches nothing.

## 2. Data

The raw file `dataset/hotel_bookings.csv` has 119,390 rows and 32 columns from a City Hotel and a Resort Hotel. One row is one reservation. The download source, version and licence still have to be recorded.

## 3. Data flow

```
dataset/hotel_bookings.csv                 119,390 rows, 32 columns
        |  data notebook: de-duplicate, clean, correct invalid values, explore
        v
notebooks/outputs/ (not committed)         87,396 rows, 30 columns
        |  splitting_data.ipynb: stratified 80/20, seed 42
        v
dataset/train.csv (69,916)                 dataset/test.csv (17,480)
        |  src/common.py: select inputs, scale, one-hot encode, cross-validate
        v
models/<name>.joblib                       results/<name>.json
```

## 4. Files

| File | Coding role | Business value |
|---|---|---|
| `src/common.py` | Settings, paths, split, preprocessing, metrics, saving | One rule for every experiment, so results are comparable |
| `src/__init__.py` | Makes `src` an importable package | Notebooks reuse the code instead of copying it |
| `requirements.txt` | Libraries and versions | The same results on another computer |
| `notebooks/Hotel_Cancellation_baseline_data_working.ipynb` | Audit, cleaning, statistics, plots | Shows who cancels and how reliable the data is |
| `notebooks/splitting_data.ipynb` | Creates the official train and test files | Every model is examined on the same bookings |
| `dataset/train.csv`, `dataset/test.csv` | The fixed split | Removes "different data" as a reason for different scores |
| `notebooks/models/logistic_regression.ipynb` | Linear model, end to end | A simple reference that is easy to explain |
| `notebooks/models/xgboost.ipynb` | Boosted-tree model, end to end | Stronger ranking of risky bookings |
| `models/*.joblib` | Trained pipeline (preprocessing and model) | Can be connected to a booking system |
| `results/*.json` | Scores and curve points | Input for comparisons and dashboards |

## 5. Data preparation

| Step | What was done in code | Why it matters to the business |
|---|---|---|
| Exact duplicates | `drop_duplicates(keep="first")` removed 31,994 rows (26.8%) | Repeated records would inflate counts and distort cancellation rates. There is no booking ID, so some identical rows may be real; this is an assumption |
| Outcome columns | `reservation_status` and `reservation_status_date` removed | They state what happened and are unknown when booking |
| Missing `company` (82,137) | Label `No company` | Most likely the booking did not come through a company |
| Missing `agent` (12,193) | Label `No agent` | Absence of an agent is information |
| Missing `country` (452) | Label `Unknown` | The booking is kept |
| Missing `children` (4) | Set to 0 | Simple and explainable |
| `meal = Undefined` | Merged with `SC` | One meaning, one category |
| Negative `adr` (1 row) | Set to missing, filled with the median | A negative price is not valid |
| Zero guests (166) | `adults = 2` | A room cannot be booked for nobody |
| Zero nights (651) | 1 night, weekend or week night by arrival day | Every use of a room counts as at least one night |
| Zero `adr` (1,778) | Kept | Complimentary stays are possible |
| Outliers | Kept | Long lead times and long stays are real bookings. A few extreme values should be checked with the hotel |
| Feature engineering | None | Every input can be traced to an original booking field |

### 5.1 Why the zero correction ignores the outcome

One option was to correct a zero only when the booking was not canceled. It was rejected: every zero left in the data would then belong to a canceled booking, so a model could read "zero" as "canceled" (target leakage). A new booking also has no outcome yet, so the rule could not be applied in real use. The same correction is applied to every row. The booking form should require at least one guest and one night.

## 6. What the data shows

| Finding | Value | Possible use |
|---|---|---|
| Cancellation rate | 27.49% (24,025 of 87,396) | Size of the problem |
| City Hotel vs Resort Hotel | 30.0% vs 23.5% | Follow up City Hotel first |
| Mean lead time, canceled vs kept | 106 vs 70 days | Reconfirm bookings made far ahead |
| Mean daily rate, canceled vs kept | 118 vs 102 | Watch high-price reservations |
| Online travel agencies | 59% of bookings, 35.4% canceled | Largest volume to improve |
| Non Refund deposit | 94.7% canceled | Unexpected; confirm with the hotel before acting |
| Highest months | August 32.2%, July 31.8% | Plan overbooking by season |
| Lowest months | November 21.1%, January 22.1% | Less protection needed |

These are associations, not proof of cause.

## 7. Train and test split

- **Coding:** `train_test_split` with `test_size=0.2`, `stratify` on the target and `random_state=42`. `load_data()` compares an MD5 fingerprint of both files and stops if they differ from the official ones.
- **Business:** 80% of bookings teach the models and 20% are kept unseen to estimate performance on new reservations. Both parts have the same cancellation rate.

## 8. Model inputs and data leakage

A column is used only if it is treated as known when the booking is created.

### 8.1 Excluded

| Column | Reason |
|---|---|
| `reservation_status`, `reservation_status_date` | The outcome itself |
| `assigned_room_type` | The room actually given is decided later |
| `booking_changes` | Changes happen after the booking is made |
| `days_in_waiting_list` | Known only after the booking is confirmed |
| `required_car_parking_spaces` | No booking with a parking space was canceled, which suggests it is recorded at arrival |
| `total_of_special_requests` | Requests can be added after booking |

### 8.2 Used (24 columns)

- **Numeric (13):** `lead_time`, `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `adr`
- **Categorical (11):** `hotel`, `arrival_date_month`, `meal`, `country`, `market_segment`, `distribution_channel`, `reserved_room_type`, `deposit_type`, `agent`, `company`, `customer_type`

**Assumptions to confirm with the hotel:** `adr`, `deposit_type`, `country`, `agent` and `company` are taken as known at booking. The dataset was recorded as of the day before arrival, so some values (including guests and nights) may have been amended, and `country` may only be confirmed at check-in.

## 9. Preprocessing

| Part | Coding view | Business view |
|---|---|---|
| `StandardScaler` | Numbers get mean 0 and standard deviation 1 | Large units such as lead time do not dominate |
| `OneHotEncoder(handle_unknown="ignore")` | Each category becomes a 0/1 column; 24 inputs become 882 | No agent or country looks "bigger" than another, and a new one does not stop the system |
| `Pipeline` | Preprocessing is fitted on training data, and inside cross-validation on each training fold only | Test results are an honest estimate |

## 10. Shared code (`src/common.py`)

| Function | What it does |
|---|---|
| `split_data(df)` | The official stratified 80/20 split |
| `split_features(df)` | Returns inputs and target and drops the excluded columns |
| `load_data()` | Checks and reads the official files |
| `build_preprocessor(X)` | Scaling and one-hot encoding by column type |
| `build_pipeline(model, X)` | Preprocessing and model in one object |
| `scores(y_true, pred, proba)` | Accuracy, precision, recall, F1, F2, ROC-AUC, PR-AUC |
| `run_experiment(model, ...)` | 5-fold cross-validation, final fit and test evaluation |
| `save_results(...)` | Writes the `.joblib` and `.json` files |

## 11. Models

| Model | Settings | How it works | Why it was chosen |
|---|---|---|---|
| Logistic Regression | `max_iter=5000`, `random_state=42` | A weighted sum of the inputs becomes a probability | Fast, explainable, a minimum level to beat |
| XGBoost | Library defaults, `eval_metric="logloss"`, `random_state=42` | Trees are added one by one to correct earlier errors | Can capture non-linear patterns and combinations |

No hyperparameter tuning was done. Validation is stratified 5-fold cross-validation on the training set.

## 12. Results

| Metric | Logistic Regression | XGBoost |
|---|---|---|
| CV accuracy (mean) | 0.764 | 0.804 |
| CV F1 (mean) | 0.464 | 0.604 |
| CV F1 (std) | 0.003 | 0.009 |
| Test accuracy | 76.7% | 80.3% |
| Test precision | 62.6% | 67.1% |
| Test recall | 38.0% | 55.4% |
| Test F1 | 0.473 | 0.607 |
| Test F2 | 0.412 | 0.574 |
| Test ROC-AUC | 0.810 | 0.873 |
| Test PR-AUC | 0.609 | 0.718 |

### 12.1 Test set in booking terms (4,805 real cancellations)

| Outcome | Logistic Regression | XGBoost |
|---|---|---|
| Kept bookings correctly left alone | 11,586 | 11,367 |
| False alarms | 1,089 | 1,308 |
| Missed cancellations | 2,980 | 2,141 |
| Caught cancellations | 1,825 | 2,664 |

XGBoost catches 839 more cancellations than Logistic Regression, with 219 more false alarms.

- **Missed cancellation:** a room may stay empty.
- **False alarm:** a genuine guest may be asked for extra confirmation.

### 12.2 What the models rely on

In XGBoost, `agent` (28%), `country` (24%), `market_segment` (13%) and `deposit_type` (7%) carry the most importance. Importance does not show direction and favours columns with many categories. In Logistic Regression, several large weights belong to single company, agent or country codes, so they should be read with caution. Treating guests differently by nationality can raise fairness and legal questions.

### 12.3 Decision threshold

The models flag a booking when the probability is at least 0.5. These figures come from out-of-fold predictions on the training data:

| Model | Threshold | Precision | Recall | F1 | Share flagged |
|---|---|---|---|---|---|
| Logistic Regression | 0.5 | 0.62 | 0.37 | 0.46 | 17% |
| Logistic Regression | 0.3 | 0.51 | 0.72 | 0.60 | 39% |
| XGBoost | 0.5 | 0.68 | 0.54 | 0.60 | 22% |
| XGBoost | 0.3 | 0.55 | 0.85 | 0.66 | 43% |

A low threshold suits a cheap action such as an automatic reminder. A costly action such as requiring a deposit needs a higher one. The saved models use 0.5.

## 13. Saved files

`models/<name>.joblib` holds preprocessing and model together, so it accepts raw booking columns. Load only files from this repository, with the versions in `requirements.txt`.

`results/<name>.json` holds: `model_name`, `dataset_version`, `features`, `cv_accuracy_mean/std`, `cv_f1_mean/std`, `best_parameters` (empty, no tuning), `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `test_f2`, `roc_auc`, `pr_auc`, `confusion_matrix`, `roc_curve`, `precision_recall_curve`, `training_time_seconds`.

## 14. How to reproduce

1. `pip install -r requirements.txt`
2. Open a model notebook in `notebooks/models/` and run all cells. It reads the committed train and test files.
3. Only if the cleaning rules change: run the data notebook, then `splitting_data.ipynb`, then update the fingerprints in `src/common.py` and retrain.

## 15. Limitations

- The split is random, not by date, so performance on a future season is not measured.
- The timing of several inputs is assumed (section 8.2).
- Corrected guests and nights are estimates (under 1% of bookings).
- No tuning, no feature engineering, no outlier treatment.
- The data covers two hotels and may not transfer to others.
