# Hotel Booking Cancellation Prediction: Project Documentation

This document records the shared data work, the shared code, and the Logistic Classification and XGBoost models. Each decision is explained from the coding side and from the business side.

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
| `notebooks/feature_engineering.ipynb` | Tests new features one at a time | Shows which new information improves the risk score |
| `dataset/train_fe.csv`, `dataset/test_fe.csv` | The split plus the kept feature | Shared input for the next models |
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
| Feature engineering | Done as a separate stage (section 15) | The baseline stays comparable |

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
| Logistic Classification | `max_iter=5000`, `random_state=42` | A weighted sum of the inputs becomes a probability | Fast, explainable, a minimum level to beat |
| XGBoost | Library defaults, `eval_metric="logloss"`, `random_state=42` | Trees are added one by one to correct earlier errors | Can capture non-linear patterns and combinations |

No hyperparameter tuning was done. Validation is stratified 5-fold cross-validation on the training set.

## 12. Results

| Metric | Logistic Classification | XGBoost |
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

| Outcome | Logistic Classification | XGBoost |
|---|---|---|
| Kept bookings correctly left alone | 11,586 | 11,367 |
| False alarms | 1,089 | 1,308 |
| Missed cancellations | 2,980 | 2,141 |
| Caught cancellations | 1,825 | 2,664 |

XGBoost catches 839 more cancellations than Logistic Classification, with 219 more false alarms.

- **Missed cancellation:** a room may stay empty.
- **False alarm:** a genuine guest may be asked for extra confirmation.

### 12.2 What the models rely on

In XGBoost, `agent` (28%), `country` (24%), `market_segment` (13%) and `deposit_type` (7%) carry the most importance. Importance does not show direction and favours columns with many categories. In Logistic Classification, several large weights belong to single company, agent or country codes, so they should be read with caution. Treating guests differently by nationality can raise fairness and legal questions.

### 12.3 Decision threshold

The models flag a booking when the probability is at least 0.5. These figures come from out-of-fold predictions on the training data:

| Model | Threshold | Precision | Recall | F1 | Share flagged |
|---|---|---|---|---|---|
| Logistic Classification | 0.5 | 0.62 | 0.37 | 0.46 | 17% |
| Logistic Classification | 0.3 | 0.51 | 0.72 | 0.60 | 39% |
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
- No tuning and no outlier treatment. Feature engineering was tested with Logistic Classification only (section 15).
- The data covers two hotels and may not transfer to others.

## 15. Feature engineering (Logistic Classification)

Notebook: `notebooks/feature_engineering.ipynb`.

### 15.1 Method

1. The official 80/20 split is made once. The test set is not used to choose features.
2. Each new feature is added alone to the training data and Logistic Classification is scored with the same stratified 5 folds.
3. Mean F1, mean recall and their standard deviations are recorded.
4. **Rule, fixed before the results:** keep a feature if mean F1 rises by at least 0.005 and improves in all 5 folds.
5. Features that pass alone are then added one by one, best first, under the same rule.
6. The model is fitted on the whole training set with the kept features and tested.

Baseline (no new features): F1 0.4644 ± 0.0027, recall 0.3724 ± 0.0040.

### 15.2 Effect of every feature, each added alone

| Feature | Code | Business meaning | CV F1 (mean ± std) | F1 change | CV recall (mean ± std) | Decision | Reason |
|---|---|---|---|---|---|---|---|
| `total_nights` | weekend nights + week nights | Length of the stay | 0.4645 ± 0.0031 | +0.0002 | 0.3725 ± 0.0041 | Drop | A sum of two inputs; a linear model can already build it |
| `weekend_share` | weekend nights / all nights | Leisure weekend or working-week stay | 0.4646 ± 0.0027 | +0.0003 | 0.3728 ± 0.0033 | Drop | Little information beyond the two night counts |
| `total_guests` | adults + children + babies | Size of the party | 0.4643 ± 0.0029 | -0.0001 | 0.3722 ± 0.0041 | Drop | A sum of existing inputs |
| `is_family` | 1 if children or babies > 0 | Family booking | 0.4655 ± 0.0034 | +0.0011 | 0.3736 ± 0.0045 | Drop | Already carried by `children` and `babies` |
| `has_prev_cancel` | 1 if previous_cancellations > 0 | Guest who canceled before, a clear warning sign | 0.4702 ± 0.0034 | +0.0059 | 0.3780 ± 0.0049 | Drop | Real jump in risk, but the extra gain over the lead time groups is below the rule |
| `prev_total` | previous cancellations + previous kept bookings | How much history the hotel has with the guest | 0.4644 ± 0.0031 | +0.0000 | 0.3724 ± 0.0044 | Drop | A sum of existing inputs |
| `prev_cancel_ratio` | previous cancellations / previous bookings | Reliability of a returning guest | 0.4699 ± 0.0028 | +0.0055 | 0.3771 ± 0.0045 | Drop (borderline) | Passes alone; just under the threshold on top of the lead time groups |
| `lead_time_group` | `pd.cut` of lead_time: 0-7, 8-30, 31-90, 91-180, 180+ | How far ahead the guest booked | 0.5016 ± 0.0034 | +0.0372 | 0.4106 ± 0.0041 | **Keep** | Captures the non-linear rise of cancellations with lead time |
| `lead_time_log` | `np.log1p(lead_time)` | Same idea on a compressed scale | 0.4993 ± 0.0021 | +0.0349 | 0.4111 ± 0.0035 | Drop | Repeats what the groups already describe |
| `arrival_dow` | weekday of the arrival date | Weekend or weekday arrival | 0.4673 ± 0.0027 | +0.0030 | 0.3754 ± 0.0035 | Drop | Weak and unstable between folds |
| `booking_month` | month of arrival date minus lead_time | When the guest decided to book | 0.4656 ± 0.0038 | +0.0012 | 0.3730 ± 0.0041 | Drop | Built from inputs the model already has |
| `booking_dow` | weekday of arrival date minus lead_time | Booking behaviour during the week | 0.4658 ± 0.0018 | +0.0014 | 0.3737 ± 0.0039 | Drop | Very weak signal |
| `month_sin_cos` | sine and cosine of the arrival month | The yearly cycle | 0.4638 ± 0.0026 | -0.0006 | 0.3719 ± 0.0036 | Drop | One-hot months already give each month a weight |
| `season` | month mapped to four seasons | High and low season | 0.4642 ± 0.0023 | -0.0002 | 0.3722 ± 0.0035 | Drop | A coarser copy of the month |
| `adr_per_person` | adr / (adults + children) | Price paid per guest | 0.4653 ± 0.0034 | +0.0009 | 0.3731 ± 0.0045 | Drop | Consistent but negligible |
| `booking_value` | adr x nights | Money at risk if canceled | 0.4642 ± 0.0032 | -0.0001 | 0.3723 ± 0.0045 | Drop | No predictive gain; still useful to rank flagged bookings |
| `has_agent` | 1 if an agent is recorded | Booked through an intermediary | 0.4645 ± 0.0030 | +0.0001 | 0.3725 ± 0.0041 | Drop | Already in the one-hot agent columns |
| `has_company` | 1 if a company is recorded | Corporate booking | 0.4638 ± 0.0022 | -0.0005 | 0.3717 ± 0.0032 | Drop | Already in the one-hot company columns |
| `segment_deposit` | market segment joined with deposit type | Channel and payment policy together | 0.4640 ± 0.0030 | -0.0003 | 0.3719 ± 0.0038 | Drop | Adds little to the two separate columns |
| `hotel_segment` | hotel joined with market segment | Channel behaviour in each hotel | 0.4649 ± 0.0030 | +0.0005 | 0.3727 ± 0.0041 | Drop | Adds little to the two separate columns |
| `is_local` | 1 if country is PRT | Domestic or foreign guest | 0.4645 ± 0.0031 | +0.0002 | 0.3725 ± 0.0045 | Drop | Already in the one-hot country columns |

### 15.3 Combining

| Added | CV F1 | Extra gain | Folds better | Decision |
|---|---|---|---|---|
| `lead_time_group` | 0.5016 | +0.0372 | 5 | Keep |
| `lead_time_log` on top | 0.5010 | -0.0006 | 2 | Drop |
| `has_prev_cancel` on top | 0.5058 | +0.0042 | 5 | Drop |
| `prev_cancel_ratio` on top | 0.5066 | +0.0050 (0.00495) | 5 | Drop (borderline) |

### 15.4 The kept feature

**Coding:** `pd.cut(lead_time, [-1, 7, 30, 90, 180, inf])`, then one-hot encoded with the other categories. It uses only the value of its own row, so it does not leak information. `lead_time` itself stays in the model.

**Business:** the cancellation rate in the training data by group:

| Days booked ahead | Bookings | Canceled |
|---|---|---|
| 0-7 | 14,657 | 8.3% |
| 8-30 | 13,069 | 25.5% |
| 31-90 | 18,271 | 32.0% |
| 91-180 | 14,460 | 35.0% |
| 180+ | 9,459 | 39.6% |

Bookings made within a week need little follow-up. Bookings made months ahead are better candidates for a reconfirmation message.

### 15.5 Result

| Metric | Without | With `lead_time_group` |
|---|---|---|
| CV F1 | 0.464 | 0.502 |
| CV recall | 0.372 | 0.411 |
| Test precision | 62.6% | 64.5% |
| Test recall | 38.0% | 41.5% |
| Test F1 | 0.473 | 0.505 |
| Test ROC-AUC | 0.810 | 0.825 |
| Caught cancellations (of 4,805) | 1,825 | 1,992 |
| False alarms | 1,089 | 1,097 |

On the test set the model catches 167 more cancellations with 8 more false alarms.

**Note:** the test set had already been scored by earlier versions of the model. The choice of features relied on cross-validation only.

### 15.6 Using the result

- `dataset/train_fe.csv` and `dataset/test_fe.csv` are the official files plus `lead_time_group`.
- The saved model `models/logistic_classification_fe.joblib` expects the 24 booking inputs plus `lead_time_group`, so an application must compute it for each new booking.
- A feature that helps a linear model may not help tree models. Each model should be compared with and without it.

### 15.7 Proposed cleaning and feature list

| Item | How it is handled |
|---|---|
| `total_guests = adults + children + babies` | Tested (15.2). F1 change -0.0001, not kept |
| `got_same_room = reserved_room_type == assigned_room_type` | Tested, **not allowed**: CV F1 0.4952 ± 0.0034 against 0.4644, but the room is assigned around arrival (target leakage). Only 4.8% of bookings with a different room are canceled, against 31.5% with the same room |
| `company`: 1 if not missing, else 0 | Tested as `has_company`. Missing values are labeled `No company` in cleaning. F1 change -0.0005, not kept; the company ID stays in the model |
| `agent`: ID as text, `No agent` if missing | Done in data cleaning and read as text |
| Drop `reservation_status`, `reservation_status_date` | Done in data cleaning |

The model is called Logistic Classification in this document. In code it is the scikit-learn class `LogisticRegression`; some file names keep `logistic_regression`.

## 16. XGBoost with the engineered data

Notebook: `notebooks/models/xgboost_fe.ipynb`, trained on `train_fe.csv`. It replaces the XGBoost run without feature engineering, whose scores are kept here and in section 12.

| Metric | Without | With `lead_time_group` |
|---|---|---|
| CV F1 | 0.604 ± 0.009 | 0.607 ± 0.006 |
| Test F1 | 0.607 | 0.606 |
| Test recall | 55.4% | 54.8% |
| Test precision | 67.1% | 67.7% |
| Test ROC-AUC | 0.873 | 0.872 |
| Caught / missed / false alarms | 2,664 / 2,141 / 1,308 | 2,631 / 2,174 / 1,253 |

**Coding:** the feature carries 0.5% of the model importance; so it adds little to the trees.

**Business:** the feature does not change which bookings XGBoost can protect. It matters for the linear model.

Files: `models/xgboost_fe.joblib`, `results/xgboost_fe.json`. The files `notebooks/models/xgboost.ipynb`, `models/xgboost.joblib` and `results/xgboost.json` are removed; where earlier sections mention them, use the `_fe` versions.

## 17. Features combined (Logistic Classification)

Cross-validation on the training set, compared with `lead_time_group` alone (F1 0.502) on the same folds.

| Set | CV F1 | CV recall | Gain | Folds better |
|---|---|---|---|---|
| `lead_time_group` + previous history + booking channel | 0.507 ± 0.003 | 0.415 | +0.005 | 5 |
| All features except `lead_time_log` | 0.508 ± 0.005 | 0.417 | +0.006 | 4 |
| All features | 0.511 ± 0.005 | 0.420 | +0.009 | 5 |

**Coding:** features that fail one by one still add a little together, and two of these sets pass the threshold.

**Business:** `lead_time_group` alone brings +0.037 and is easy to explain and to compute. The rest adds less than 0.009 and needs many more fields, so it was not adopted. This is a choice for simplicity, not proof that the other features carry no information.

