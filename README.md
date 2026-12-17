# Hotel Booking Cancellation Prediction

Predicts whether a booking will be canceled, **at the moment it is made**.
Covers data preparation, Logistic Classification (baseline) and XGBoost.

## Setup
```
pip install -r requirements.txt
```

## Run order
1. `notebooks/02_data_cleaning.ipynb`
2. `notebooks/04_preprocessing.ipynb` (official 80/20 split)
3. `notebooks/models/logistic_regression.ipynb` (cleaned data)
4. `notebooks/feature_engineering.ipynb` (writes `train_fe.csv`, `test_fe.csv`)
5. `notebooks/models/xgboost.ipynb` (engineered data)

## Using the shared data and paths
Every model notebook loads data the same way:
```python
from src.common import load_data

X_train, X_test, y_train, y_test = load_data(engineered=True)   # False = cleaned data
```
All paths are defined in `src/common.py`, so no notebook contains a machine-specific path.

## Web application

**Front end**
```
cd front_end
npm install
npm run dev
```

**Back end**
```
cd back_end
pip install fastapi uvicorn
uvicorn main:app --reload
```
