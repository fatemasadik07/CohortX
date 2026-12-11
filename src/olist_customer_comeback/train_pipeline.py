"""Train and compare models for the question:
   After a customer's first order, will they buy again within 180 days?

Run from the project root:
    python -m olist_customer_comeback.train_pipeline

Two experiments are run and reported separately (their numbers must not be compared directly,
because they use different information):
    "checkout" -> only what is known when the first order is placed
    "full"     -> the instructor's feature set (adds delivery time, delay and review score)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import CAT_FEATURES, CHECKOUT_NUM, NUM_FEATURES, time_split
from .paths import REPORTS_DIR
from .pipeline import run_pipeline

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
RANDOM_STATE = 42
TEST_SHARE = 0.20      # the newest 20% of customers are the test set
PURGE = True           # True: drop train customers whose 180-day answer overlaps the test period
                       # False: plain chronological split (exactly like the instructor's notebook)
THRESHOLD = 0.5        # cut-off used for precision / recall / F1

FEATURE_SETS = {
    "checkout": (CHECKOUT_NUM, CAT_FEATURES),
    "full": (NUM_FEATURES, CAT_FEATURES),
}


def prepare_split(feature_set, df=None):
    """Chronological train/test split. Returns X_train, y_train, X_test, y_test."""
    if df is None:
        df = run_pipeline(save=False)
    num_features, cat_features = FEATURE_SETS[feature_set]
    columns = num_features + cat_features

    train, test = time_split(df, test_share=TEST_SHARE, purge=PURGE)
    train = train.sort_values("order_purchase_timestamp")   # time-based CV needs sorted rows
    return train[columns], train["target"], test[columns], test["target"]


def make_preprocess(num_features, cat_features):
    """Numbers: fill missing with the median, then scale.
    Categories: fill missing with 'unknown', then one-hot encode (rare categories are grouped)."""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)),
    ])
    return ColumnTransformer([
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features),
    ])


def make_models(num_features, cat_features, cv):
    """The models we compare. Every model gets its own fresh preprocessing."""
    def pipe(model):
        return Pipeline([("preprocess", make_preprocess(num_features, cat_features)),
                         ("model", model)])

    # Grid search: try several values of C (regularization strength) with time-based CV
    grid = GridSearchCV(
        pipe(LogisticRegression(class_weight="balanced", max_iter=2000)),
        param_grid={"model__C": [0.001, 0.01, 0.1, 1, 10]},
        cv=cv, scoring="average_precision", n_jobs=-1,
    )
    return {
        "Dummy (baseline)": pipe(DummyClassifier(strategy="prior")),
        "Logistic Regression": pipe(LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Logistic Regression (tuned)": grid,
        "Random Forest": pipe(RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1)),
    }


def evaluate(model, X, y, threshold=THRESHOLD):
    """All the metrics we report. Returns (dict of metrics, predicted probabilities)."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    base_rate = y.mean()

    # ranking metrics: sort customers from most to least likely to come back
    y_sorted = y.values[np.argsort(-proba, kind="stable")]
    metrics = {
        "PR-AUC": average_precision_score(y, proba),
        "ROC-AUC": roc_auc_score(y, proba),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1-score": f1_score(y, pred, zero_division=0),
    }
    for share in (0.05, 0.10):
        k = int(len(y) * share)
        precision_at_k = y_sorted[:k].mean()
        metrics[f"Precision@top{int(share * 100)}%"] = precision_at_k
        metrics[f"Lift@top{int(share * 100)}%"] = precision_at_k / base_rate
    return metrics, proba


def train_models(feature_set="full", df=None, save_model=True):
    """Train every model on the train set, choose the best one using ONLY the train set
    (cross-validation), then report all models on the untouched test set.

    Returns (results table, dict of fitted models)."""
    X_train, y_train, X_test, y_test = prepare_split(feature_set, df)
    num_features, cat_features = FEATURE_SETS[feature_set]

    print(f"\n=== Feature set: {feature_set} ===")
    print(f"Train: {len(X_train):,} customers, {int(y_train.sum())} repeat buyers ({y_train.mean():.2%})")
    print(f"Test : {len(X_test):,} customers, {int(y_test.sum())} repeat buyers ({y_test.mean():.2%})")

    # time-based cross-validation: always train on older customers, validate on newer ones
    cv = TimeSeriesSplit(n_splits=5)
    models = make_models(num_features, cat_features, cv)

    rows, fitted = [], {}
    for name, model in models.items():
        if name == "Logistic Regression (tuned)":
            model.fit(X_train, y_train)               # the grid search does its own CV
            cv_score = model.best_score_
            fitted[name] = model.best_estimator_
        else:
            cv_score = cross_val_score(model, X_train, y_train, cv=cv,
                                       scoring="average_precision").mean()
            model.fit(X_train, y_train)
            fitted[name] = model
        metrics, _ = evaluate(fitted[name], X_test, y_test)
        rows.append({"Feature set": feature_set, "Model": name, "CV PR-AUC (train)": cv_score, **metrics})
        print(f"  {name:<30} CV PR-AUC {cv_score:.4f} | test PR-AUC {metrics['PR-AUC']:.4f}")

    results = pd.DataFrame(rows)

    # choose the best model by cross-validation on the train set (never by the test set)
    real_models = results[results["Model"] != "Dummy (baseline)"]
    best_name = real_models.loc[real_models["CV PR-AUC (train)"].idxmax(), "Model"]
    results["Selected"] = results["Model"] == best_name
    print(f"  Selected by cross-validation: {best_name}")

    if save_model:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": fitted[best_name], "name": best_name, "feature_set": feature_set,
             "features": num_features + cat_features},
            MODELS_DIR / f"best_model_{feature_set}.joblib",
        )
    return results, fitted


if __name__ == "__main__":
    data = run_pipeline(save=False)
    all_results = [train_models(name, data)[0] for name in FEATURE_SETS]
    table = pd.concat(all_results, ignore_index=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "model_results.csv", index=False)
    print("\nTest-set results:")
    print(table.drop(columns=["Selected"]).round(4).to_string(index=False))
    print("\nSaved to:", REPORTS_DIR / "model_results.csv")
