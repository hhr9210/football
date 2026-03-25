"""
baselines.py
------------
Traditional ML classifiers trained on the 6 team-style metrics.

Why compare with traditional ML?
---------------------------------
GNN models learn from the raw graph structure, while traditional classifiers
operate on hand-crafted metrics extracted from the same graphs.  The
comparison quantifies how much information is preserved by the 6 aggregated
metrics versus the full graph topology.  If GNN outperforms traditional ML,
it validates the hypothesis that structural graph features carry tactical
information beyond what scalar summaries can capture.

Models
------
- Logistic Regression  (linear, interpretable baseline)
- Random Forest        (ensemble, handles non-linearity, feature importance)
- SVM with RBF kernel  (margin-based, strong on normalised features)
- Gradient Boosting    (HistGradientBoosting for speed on large datasets)

Public API
----------
  train_baselines(X_train, y_train)              → dict of fitted models
  evaluate_baselines(models, X_test, y_test)     → dict of result dicts
  get_all_predictions(models, X_test)            → dict of prediction arrays
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Fit all traditional ML classifiers on the training set.

    Each model is wrapped in a Pipeline that first standardises the input
    features (important for LR and SVM).

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
    y_train : np.ndarray, shape (n_samples,)

    Returns
    -------
    dict mapping model name → fitted sklearn Pipeline / estimator
    """
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
                C=1.0,
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=42,
            )),
        ]),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300,
            random_state=42,
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)

    return models


def evaluate_baselines(
    models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Evaluate every fitted model on the test set.

    Parameters
    ----------
    models : dict  (output of train_baselines)
    X_test : np.ndarray
    y_test : np.ndarray

    Returns
    -------
    dict mapping model name → result dict with keys:
        accuracy, macro_f1, confusion_matrix, classification_report
    """
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        results[name] = {
            "accuracy":               float(accuracy_score(y_test, y_pred)),
            "macro_f1":               float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "confusion_matrix":       confusion_matrix(y_test, y_pred),
            "classification_report":  classification_report(y_test, y_pred, zero_division=0),
            "y_pred":                 y_pred,
        }
    return results


def get_all_predictions(models: dict, X_test: np.ndarray) -> dict:
    """Return raw predictions for every model without computing metrics."""
    return {name: model.predict(X_test) for name, model in models.items()}
