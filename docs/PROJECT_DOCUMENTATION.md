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
| Negative price (1) | Median |
| Zero guests (166) | 2 adults |
| Zero nights (651) | 1 night |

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

## 5. Feature engineering (Logistic Classification)
Features are added one on top of another; each step is compared with the last accepted one.

| Step | CV F1 | CV recall | Decision |
|---|---|---|---|
| Baseline | 0.4644 | 0.3724 | Reference |
| + `total_nights` (replaces two columns) | 0.4646 | 0.3726 | Accepted |
| + `total_guests` (replaces three columns) | 0.4640 | 0.3717 | Accepted |
| + `lead_time_group` (replaces `lead_time`) | 0.4985 | 0.4063 | Accepted, final: 21 inputs |
| + `season` | 0.4969 | 0.4047 | Not accepted |
| + `got_same_room` | 0.5263 | 0.4403 | Rejected, leakage |

## 6. Results
Evaluation uses the team functions in `notebooks/models/evaluation.py`. Cross-validation is on the training set, the test columns are on the 17,480 test bookings. Results are saved in `notebooks/models/results/` and models in `notebooks/models/saved_models/`.

| Model | Data | CV F1 | Test precision | Test recall | Test F1 | Test F2 |
|---|---|---|---|---|---|---|
| Logistic Classification | cleaned | 0.464 | 62.6% | 38.0% | 0.473 | 0.412 |
| Logistic Classification | engineered | 0.498 | 64.4% | 40.6% | 0.498 | 0.439 |
| XGBoost | engineered | 0.605 | 67.8% | 54.5% | 0.604 | 0.567 |

XGBoost has CV F1 0.604 without feature engineering and 0.605 with it: no real difference.

## 7. Not done yet
Outlier handling (waiting for the outlier analysis), class weights and hyperparameter tuning (to be agreed with the team).
