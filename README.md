# Hotel Booking Cancellation Prediction

A machine-learning project that predicts whether a hotel booking will be canceled, **at the moment the booking is made**, and a web application (StayWise) built on the best model.

- **Problem:** binary classification of `is_canceled` (1 = canceled).
- **Data:** Hotel Booking Demand dataset, 119,390 bookings from a City Hotel (Lisbon) and a Resort Hotel (Algarve). After cleaning: 87,396 bookings, 27.5% canceled.
- **Main metric:** F1 of the canceled class, read together with recall (a missed cancellation costs more than a false alarm) and precision.
- **Team:** Nora (business understanding, EDA, Naive Bayes, Decision Tree), Waseem (data preparation, Logistic Regression, XGBoost), Hamza (evaluation, Dummy, Random Forest, SVM).

## 1. Setup

Python 3.11 or newer.

```
pip install -r requirements.txt
```

`scikit-learn` and `xgboost` are pinned to exact versions because the saved models only load with the version that created them.

## 2. Project structure

```
data/raw/                  original dataset (hotel_bookings.csv)
data/processed/            cleaned data, official train/test split, engineered versions (*_fe.csv)
src/common.py              shared paths, official split, leakage list, preprocessing, load_data()
notebooks/                 data understanding, cleaning, EDA, preprocessing, feature engineering
notebooks/models/          one notebook per model + evaluation.py (shared evaluation functions)
notebooks/models/results/  one JSON of results per model
notebooks/models/saved_models/   saved pipelines (.joblib)
docs/PROJECT_DOCUMENTATION.md    data preparation and Logistic / XGBoost documentation
back_end/                  FastAPI service for the web application
front_end/                 React web application
```

## 3. Shared rules (the same for every model)

| Item | Value |
|---|---|
| Split | stratified 80% train / 20% test, `random_state=42` (files in `data/processed`, verified by checksum) |
| Cross-validation | stratified 5-fold, seed 42, on the training set only (`cv` in `evaluation.py`) |
| Inputs | 21 engineered features (`train_fe.csv`, `test_fe.csv`) |
| Leakage | columns known only after booking are removed (list in `src/common.py`, e.g. `reservation_status`) |
| Test set | used once for the final evaluation, never for tuning or choosing features |
| Tuning | `GridSearchCV` or `RandomizedSearchCV` with the same 5-fold cross-validation |

Every model notebook loads the data the same way:

```python
from src.common import load_data

X_train, X_test, y_train, y_test = load_data(engineered=True)   # False = cleaned data
```

## 4. Run order for the notebooks

1. `notebooks/data_understanding.ipynb` and `notebooks/01_business_understanding.ipynb`
2. `notebooks/02_data_cleaning.ipynb` then `notebooks/03_data_preparation_audit.ipynb`
3. `notebooks/04_exploratory_analysis.ipynb`
4. `notebooks/04_preprocessing.ipynb` (official split)
5. `notebooks/feature_engineering.ipynb` (writes `train_fe.csv` and `test_fe.csv`)
6. Models in `notebooks/models/`: `dummy_classifier`, `logistic_regression` (and `_class_weight`, `_tuning`), `naive_bayes`, `decision_tree`, `random_forest` (and `_tuning`), `SVM`, `svm_rbf`, `xgboost` (and `_class_weight`, `_tuning`, `_analysis`)
7. Extra analysis: `feature_selection`, `model_diagnosis`

## 5. Results (test set, 17,480 bookings)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost, class weights (best)** | 0.780 | 0.568 | 0.837 | **0.677** | 0.878 |
| Random Forest | 0.753 | 0.531 | 0.867 | 0.658 | 0.867 |
| Decision Tree | 0.742 | 0.519 | 0.813 | 0.634 | 0.795 |
| SVM (RBF) | 0.734 | 0.510 | 0.829 | 0.631 | 0.834 |
| XGBoost, tuned | 0.809 | 0.678 | 0.581 | 0.626 | 0.878 |
| Logistic Regression, class weights | 0.731 | 0.507 | 0.812 | 0.624 | 0.825 |
| Naive Bayes | 0.716 | 0.488 | 0.704 | 0.577 | 0.759 |
| Logistic Regression (baseline) | 0.775 | 0.644 | 0.406 | 0.498 | 0.825 |
| Dummy classifier | 0.725 | 0.000 | 0.000 | 0.000 | - |

Accuracy alone is misleading: the dummy model that never predicts a cancellation already scores 72.5%. The full results (cross-validation, F2, confusion matrix, ROC data, best parameters) are in `notebooks/models/results/*.json`.

Saved pipelines (preprocessing + model) are in `notebooks/models/saved_models/`. Random Forest and SVM are not saved yet, so the web application cannot serve them.

## 6. Web application (StayWise)

A guest website for browsing and booking hotels, and a private admin area for the hotel team. **Guests never see the cancellation prediction.**

- **Guest site:** Home, Explore Hotels, Hotel Details with booking, My Bookings, Offers, About, Contact.
- **Admin area** (`/admin`): Overview, Bookings, Risk Predictions, Analytics, Model Performance, Feature Importance, Prediction History, Settings (scoring model and risk limits).
- The back end loads the saved pipelines and uses the best model by F1 automatically. Prices are the median daily rates of the dataset. Ratings, reviews and photos are sample content.

**Back end** (needs the files in `notebooks/models/saved_models/` and `data/processed/`):

```
cd back_end
pip install -r ../requirements.txt
ADMIN_PASSWORD=choose-a-password uvicorn main:app --port 8000
```

On Windows PowerShell: `$env:ADMIN_PASSWORD="choose-a-password"; uvicorn main:app --port 8000`.
Without `ADMIN_PASSWORD` the default admin password is `staywise-admin` (change it before any real use).

**Front end** (in a second terminal):

```
cd front_end
npm install
npm run dev
```

Open the address shown by Vite (usually http://localhost:5173). The front end sends `/api` requests to the back end on port 8000.

**Tests:** `cd back_end && python -m pytest tests -q`

## 7. Known limitations

- The data covers 2015 to 2017 and two hotels in Portugal, so the model may not transfer to other hotels or years.
- Duplicate rows were removed on the assumption that the data has no booking ID; this changes the share of canceled bookings from 37% (raw) to 27.5%.
- After feature engineering some bookings have identical feature values and appear in both the training and test sets, which can make results slightly optimistic.
- The decision threshold is 0.5 for all models except Random Forest, which also reports a 0.35 threshold; the final threshold is a team decision.
- Class weights raise recall at the cost of more false alarms (precision about 0.57 for the best model).
