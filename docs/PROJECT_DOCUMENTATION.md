# Data Preparation, Logistic Classification and XGBoost

## 1. Task
Binary classification of `is_canceled`. The prediction is made at the moment of booking.
Main metric: F1 of the canceled class, read with recall and precision.

## 2. Cleaning (119,390 rows to 87,396)
| Step | Treatment |
|---|---|
| 31,994 exact duplicates | Removed (assumption: no booking ID) |
| Missing `agent`, `company` | `No agent`, `No company` |
| Missing `country`, `children` | `Unknown`, 0 |
| `Undefined` categories | Merged with `SC` or `Unknown` |
| Negative price (1) | Set to missing here; filled after the split with the median of the training rows (98.49), so no test row is used |
| Zero guests (166) | 2 adults |
| Zero nights (651) | 1 night |
| Statistical outliers (IQR) | Kept, none removed or capped (decision of the data understanding stage: a statistical extreme is not an invalid record; checked again on the training set) |

## 3. Data leakage
| Column | Why it is excluded |
|---|---|
| `reservation_status`, `reservation_status_date` | The outcome itself |
| `assigned_room_type` | Given at arrival |
| `required_car_parking_spaces` | Recorded at arrival |
| `booking_changes` | Changes happen after booking |
| `days_in_waiting_list` | Known only after the waiting ends |
| `total_of_special_requests` | Requests can be added later |

## 4. Split
Stratified 80/20, seed 42: 69,916 training and 17,480 test bookings. Choices use 5-fold cross-validation on training data; the test set is used only for the final evaluation.

Every value learned from the data is calculated on the training rows only: the median price above (after the split, notebook `04_preprocessing`), and the scaling statistics and category levels, which are fitted inside the pipeline. The test files do not change when the median changes.

## 5. Feature engineering (Logistic Classification)
Features are added one on top of another; each step is compared with the last accepted one. The three new columns are built row by row with fixed rules (two sums and fixed lead-time bins 0-7, 8-30, 31-90, 91-180, 180+), so nothing is learned from the data and the same function is applied to the training and the test bookings.

| Step | CV F1 | CV recall | Decision |
|---|---|---|---|
| Baseline | 0.4644 | 0.3725 | Reference |
| + `total_nights` (replaces two columns) | 0.4642 | 0.3722 | Accepted |
| + `total_guests` (replaces three columns) | 0.4633 | 0.3710 | Accepted |
| + `lead_time_group` (replaces `lead_time`) | 0.4976 | 0.4055 | Accepted, final: 21 inputs |
| + `season` | 0.4982 | 0.4061 | Not accepted |
| + `got_same_room` | 0.5261 | 0.4399 | Rejected, leakage |

## 6. Results
Evaluation uses the team functions in `notebooks/models/evaluation.py`. Cross-validation is on the training set, the test columns are on the 17,480 test bookings. Results are saved in `notebooks/models/results/` and the trained models in `notebooks/models/saved_models/` (`.joblib`, the same names as the results files).

| Model | Data | CV F1 | Test precision | Test recall | Test F1 | Test F2 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Classification | cleaned | 0.464 | 62.6% | 38.0% | 0.473 | 0.412 | 0.810 |
| Logistic Classification | engineered | 0.498 | 64.4% | 40.8% | 0.500 | 0.441 | 0.824 |
| Logistic Classification, tuned (`C` = 1000) | engineered | 0.500 | 64.2% | 41.3% | 0.503 | 0.445 | 0.823 |
| Logistic Classification, tuned, balanced class weights | engineered | 0.625 | 50.7% | 81.1% | 0.624 | 0.724 | 0.825 |
| XGBoost | engineered | 0.605 | 67.8% | 54.5% | 0.604 | 0.567 | 0.869 |
| XGBoost, tuned | engineered | 0.621 | 67.8% | 58.1% | 0.626 | 0.598 | 0.878 |
| XGBoost, tuned, `scale_pos_weight` 2.64 | engineered | 0.672 | 56.8% | 83.8% | 0.677 | 0.765 | 0.878 |

XGBoost has CV F1 0.604 without feature engineering and 0.605 with it: no real difference.

## 7. Hyperparameter tuning
**Method** (the same approach as the course churn notebook, section 4.7). Hyperparameters are settings chosen before training. They are selected like this:
1. One setting is first looked at alone (`max_depth` of XGBoost) with training and validation F1, to see where the model stops improving and starts to memorise.
2. Several settings are then searched together: `RandomizedSearchCV` for XGBoost (40 random combinations out of 69,120) and `GridSearchCV` for Logistic Classification (every value of `C`, since there is only one setting).
3. Each combination is scored with the team 5-fold cross-validation (`cv` of `evaluation.py`, seed 42) on the training set only. The score is the F1 of the canceled class. The test set is never used to choose settings.
4. The combination with the best mean CV F1 is kept and the model is refit on the whole training set with it.
5. The tuned model is evaluated once on the test set, with the same evaluation functions as the other models.
The choice is read together with the standard deviation of the folds (about 0.006): combinations within one standard deviation of the best are not clearly different.

**Search space (XGBoost)**
| Setting | Values tried |
|---|---|
| `n_estimators` | 100, 200, 300, 500 |
| `max_depth` | 3, 4, 5, 6, 8, 10 |
| `learning_rate` | 0.01, 0.03, 0.05, 0.1, 0.2 |
| `subsample` | 0.6, 0.8, 1.0 |
| `colsample_bytree` | 0.5, 0.7, 0.9, 1.0 |
| `min_child_weight` | 1, 3, 5, 10 |
| `gamma` | 0, 0.1, 0.5, 1 |
| `reg_lambda` | 1, 5, 10 |

**Selected settings**
| Model | Selected | CV F1 before | CV F1 after |
|---|---|---|---|
| XGBoost | `n_estimators` 500, `max_depth` 10, `learning_rate` 0.05, `subsample` 0.6, `colsample_bytree` 1.0, `min_child_weight` 1, `gamma` 0.5, `reg_lambda` 1 | 0.605 | 0.621 |
| Logistic Classification | `C` = 1000 (grid 0.001 to 1000) | 0.498 | 0.500 |

The selected `n_estimators` and `max_depth` are the largest values of the grid, so a wider search might add a little. The class weights and the decision threshold are not part of the search (to be agreed by the team). If the data, the metric or the class weights change, the search has to be repeated. Notebooks: `xgboost_tuning`, `logistic_regression_tuning`. The results files contain a `best_parameters` entry next to the evaluation results.

## 8. Class weights
Only 27.5% of the bookings are canceled, so the models find too few cancellations. The weight of the canceled class was increased and compared with the model without weights, following the order of the course notebook (choose the imbalance technique, then tune with it).
1. The model is scored with and without weights using the team 5-fold cross-validation on the training set. For XGBoost several values of `scale_pos_weight` are compared (1, 1.5, 2, 2.64 and 4; 2.64 is the ratio of not-canceled to canceled bookings). For Logistic Classification the options are no weights and `class_weight="balanced"`.
2. The choice is the option with the best mean CV F1. Recall and F2 are reported too, because the team has not yet decided between F1 and F2.
3. The other settings are searched again with the weight, with the same method as section 7, because the best settings can change.
4. The final model is evaluated once on the test set.

| Model | Weights | CV F1 | CV recall | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|---|
| Logistic Classification | none | 0.500 | 41.1% | 64.2% | 41.3% | 0.503 |
| Logistic Classification | balanced, `C` = 1 | 0.625 | 81.5% | 50.7% | 81.1% | 0.624 |
| XGBoost | none | 0.621 | 57.4% | 67.8% | 58.1% | 0.626 |
| XGBoost | `scale_pos_weight` 2.64 | 0.672 | 81.6% | 56.8% | 83.8% | 0.677 |

The weights are better in all 5 folds for both models. ROC-AUC does not change (0.823 to 0.825 for Logistic Classification, 0.878 for XGBoost), so the weights move the decision point and do not improve the ranking of the bookings: more cancellations are found, with more false alarms. The decision threshold stays at 0.5 and is handled by the team later. Notebooks: `logistic_regression_class_weight`, `xgboost_class_weight`.

## 9. Model diagnosis
| Model | Training F1 | Validation F1 | Gap |
|---|---|---|---|
| Logistic Classification, tuned | 0.511 | 0.502 | 0.009 |
| XGBoost, default | 0.653 | 0.605 | 0.048 |
| XGBoost, tuned | 0.802 | 0.622 | 0.181 |

Logistic Classification underfits (too simple, flat learning curve). Tuned XGBoost fits the training data closely but has the best validation and test scores, and its learning curve is still rising, so more data would help. The tuned values lie on the flat part of the validation curves. Notebook: `model_diagnosis`.

## 10. Feature selection
Dropping one of the 21 columns at a time shows that `country`, `agent`, `lead_time_group`, `customer_type` and `arrival_date_year` matter most. Dropping the 13 columns that look unnecessary alone lowers F1 by 0.018, so no column is removed. Keeping the 100 most important of the 883 encoded columns gives the same F1. Notebook: `feature_selection`.

## 11. Feature importance and error analysis (XGBoost)
`country` and `agent` are the most important columns. Most missed cancellations (59%) have a probability between 0.3 and 0.5. Recall is low for short lead times (13.6% for 0-7 days) and for Direct, Complementary and Corporate bookings. Notebook: `xgboost_analysis`.

## 12. Data and preprocessing validation
`tests/test_data_validation.py` checks the files and their fingerprints, the split, the target, missing values (including the median price filled from the training rows), value ranges, leakage columns, the engineered features and the preprocessing. Run `python -m pytest tests -v` from the project folder.

## 13. Not done yet
After the median price was moved to the training set only, the results files and models of the Logistic Classification and XGBoost models were refitted with the saved settings (the search itself was not repeated, so `best_parameters` are the earlier ones). The numbers in sections 9 to 11 come from notebooks that were not rerun: they may move in the third decimal.

The decision threshold (after the model comparison). The diagnosis, feature selection and importance notebooks use the tuned XGBoost without weights, and must be repeated if the team adopts class weights, a different metric or changed data.
