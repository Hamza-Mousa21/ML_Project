# Project documentation: data preparation, models and deployment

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

## 13. Random Forest and SVM
Notebooks: `random_forest_tuning`, `random_forest`, `SVM`, `svm_rbf`. The same engineered files (`train_fe.csv`, `test_fe.csv`), seed 42, team 5-fold cross-validation and evaluation functions as the other models.

**Random Forest.** The settings were searched with `RandomizedSearchCV` (15 random combinations) scored on the training set with recall, precision and F2, and the model was refit on the best F2 (F2 favors recall without collapsing precision). The search space was `n_estimators` 100, 200, 300; `max_depth` 10, 15, 20, 30, none; `min_samples_leaf` 1, 2, 5, 10; `min_samples_split` 2, 5, 10; `max_features` sqrt, log2, 0.5; `class_weight` none, balanced, balanced_subsample. Selected: `n_estimators` 200, `max_depth` 15, `min_samples_leaf` 10, `min_samples_split` 10, `max_features` 0.5, `class_weight` balanced_subsample (saved in `random_forest.json` with `tuning_metric` = f2). The tuning notebook also looked for a decision threshold on out-of-fold training predictions (0.10 to 0.90, best F2 at 0.35, file `random_forest_tuned.json`). The reported results use the threshold 0.5 like the other models; 0.35 was not evaluated on the test set.

**SVM linear.** `LinearSVC` (`dual=False`, up to 10,000 iterations) inside the same pipeline, `C` = 0.1 and balanced class weights. CV F1 is 0.623 with the balanced weights against 0.474 for the default settings without weights (`default_cv` in `svm_linear.json`). It has no predicted probability: the decision score is used, with the cutoff 0, and the ROC curve is drawn from the score.

**SVM RBF.** `SVC` with the RBF kernel, `C` = 1.0, `gamma` = scale, balanced class weights. It is an additional experiment with fixed settings and no grid search (noted in `svm_rbf.json`). It has no predicted probability either.

| Model | CV F1 | Test precision | Test recall | Test F1 | Test F2 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.664 | 0.531 | 0.867 | 0.658 | 0.769 | 0.867 |
| SVM (RBF) | 0.654 | 0.515 | 0.875 | 0.648 | 0.768 | 0.848 |
| SVM (linear) | 0.623 | 0.503 | 0.821 | 0.623 | 0.728 | 0.823 |

**All models.** Sorted by test F1 (the choice of the best model agrees with the cross-validation F1, so it does not depend on the test set).

| Model | CV F1 | Test precision | Test recall | Test F1 | Test F2 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| XGBoost, class weights (best) | 0.671 | 0.568 | 0.837 | 0.677 | 0.765 | 0.878 |
| Random Forest | 0.664 | 0.531 | 0.867 | 0.658 | 0.769 | 0.867 |
| SVM (RBF) | 0.654 | 0.515 | 0.875 | 0.648 | 0.768 | 0.848 |
| Decision Tree | 0.641 | 0.506 | 0.859 | 0.637 | 0.754 | 0.823 |
| XGBoost, tuned | 0.621 | 0.678 | 0.581 | 0.626 | 0.598 | 0.878 |
| Logistic Regression, class weights | 0.625 | 0.507 | 0.811 | 0.624 | 0.724 | 0.825 |
| SVM (linear) | 0.623 | 0.503 | 0.821 | 0.623 | 0.728 | 0.823 |
| XGBoost, default | 0.605 | 0.678 | 0.545 | 0.604 | 0.567 | 0.869 |
| Naive Bayes | 0.578 | 0.488 | 0.704 | 0.577 | 0.647 | 0.759 |
| Logistic Regression, tuned | 0.500 | 0.642 | 0.413 | 0.503 | 0.445 | 0.823 |
| Logistic Regression, engineered | 0.498 | 0.644 | 0.408 | 0.500 | 0.441 | 0.824 |
| Logistic Regression, cleaned data (baseline) | 0.464 | 0.626 | 0.380 | 0.473 | 0.412 | 0.810 |
| Dummy classifier | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - |

XGBoost with class weights is best on F1 (0.677) and on ROC-AUC (0.878). Random Forest and SVM RBF find more cancellations (recall 0.87) with more false alarms (precision about 0.52); their ranking quality is lower (ROC-AUC 0.867 and 0.848).

## 14. Web application and deployment
**Application.** StaySense AI is a demo hotel website with a guest area, a partner area and an admin area (guide: `README_STAYSENSE.md`). The API (`back_end/`, FastAPI) scores every new booking with the XGBoost class-weight model (test F1 0.677) and stores the result with the booking. The score is shown in the admin area only: the booking data returned to a guest has no prediction fields, and the admin routes return an error without an admin login (checked on a local run: a guest booking returned no prediction, the admin saw probability and risk level). `tests/test_staysense_web.py` covers booking, prediction and login, and passes together with `tests/test_data_validation.py` (10 tests).

**Deployment.** The API runs on Render and the web site on Vercel, both on free plans.

| Item | Value |
|---|---|
| API | Render web service `staysense-api`, created from `render.yaml`; build `pip install -r back_end/requirements.txt`; start `uvicorn back_end.main:app`; Python 3.12.8 |
| Library versions | `back_end/requirements.txt` pins scikit-learn 1.9.1 and xgboost 3.4.1, the versions that saved the models |
| Secret | `STAYSENSE_DEMO_PASSWORD` is set in Render, not in the repository |
| Web site | Vercel project with root directory `front_end` (Vite) |
| Connection | `front_end/vercel.json` forwards `/api/*` to the Render address, so the browser calls one address and no CORS setting is needed |
| Check | `https://staysense-web.vercel.app/api/health` returns `status: ok` and `model_name: xgboost_class_weight` (checked on 25 December 2026) |

**Limits of the free plans.** The API sleeps after inactivity and the first request takes about a minute. Accounts and bookings are saved in files that are lost when the service restarts, so the deployment is suitable for a demonstration, not for real bookings. The Vercel project is deployed from a separate copy of the repository, so a change to `front_end` has to be copied there. The ML lab of the admin area can train models: it should not be used on the free plan (memory).

## 15. Not done yet
After the median price was moved to the training set only, the results files and models of the Logistic Classification and XGBoost models were refitted with the saved settings (the search itself was not repeated, so `best_parameters` are the earlier ones). The numbers in sections 9 to 11 come from notebooks that were not rerun: they may move in the third decimal.

The Decision Tree, Naive Bayes, Random Forest and SVM files were saved before this change. Refitting XGBoost, Naive Bayes, Random Forest and SVM linear on the corrected files gave the same test predictions; the Decision Tree (updated later) and SVM RBF were not checked.

The decision threshold (after the model comparison). The diagnosis, feature selection and importance notebooks use the tuned XGBoost without weights, and must be repeated if the team adopts class weights, a different metric or changed data.
