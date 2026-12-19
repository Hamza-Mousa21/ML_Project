from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score, roc_curve, confusion_matrix,
    classification_report, make_scorer
)

SEED = 42
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def evaluate_model(model, X, y):
    y_pred = model.predict(X)

    # ROC needs a continuous score, not hard 0/1 predictions
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X)[:, 1]
    else:
        y_score = model.decision_function(X)

    fpr, tpr, _ = roc_curve(y, y_score)

    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "f2": fbeta_score(y, y_pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y, y_score),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "classification_report": classification_report(
            y, y_pred, zero_division=0, output_dict=True
        ),
    }


def evaluate_cv(model, X, y, cv=cv):
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
        "roc_auc": "roc_auc",
    }
    res = cross_validate(model, X, y, cv=cv, scoring=scoring,
                         n_jobs=1, error_score="raise")

    return {
        k: {"mean": float(res[f"test_{k}"].mean()),
            "std": float(res[f"test_{k}"].std())}
        for k in scoring
    }