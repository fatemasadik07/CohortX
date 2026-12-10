from pathlib import Path
from xmlrpc import client
import mlflow
import mlflow.sklearn
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_engineering import FEATURE_COLUMNS
from .paths import REPORTS_DIR
from .pipeline import run_pipeline

try:  # XGBoost is optional: the script still runs without it
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

RANDOM_STATE = 42
TEST_SIZE = 0.20
# <repo>/src/olist_customer_comeback/train_pipeline.py -> <repo>/models
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def build_models(y_train):
    """Return the models to compare. Every model handles missing values the same way."""
    # Repeat buyers are rare, so the rare class gets more weight during training.
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)

    models = {
        "Dummy": make_pipeline(
            SimpleImputer(strategy="median"),
            DummyClassifier(strategy="prior"),
        ),
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
            ),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = make_pipeline(
            SimpleImputer(strategy="median"),
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=n_neg / max(n_pos, 1),
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        )
    return models


def best_f1_threshold(y_true, probabilities):
    """Probability cut-off that gives the best F1 score."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))]) if len(thresholds) else 0.5


def leakage_check(X_test, y_test, limit=0.5):
    """Warn if a single feature almost predicts the target on its own.

    With very few repeat buyers, one honest feature can't reach a high PR-AUC.
    If it does, that feature probably contains information from AFTER the cutoff date.
    """
    suspicious = []
    for col in X_test.columns:
        values = X_test[col].fillna(X_test[col].median())
        score = max(
            average_precision_score(y_test, values),
            average_precision_score(y_test, -values),
        )
        if score > limit:
            suspicious.append((col, round(float(score), 3)))
    if suspicious:
        print("\nWARNING: possible data leakage. These features alone score a very high PR-AUC:")
        for col, score in suspicious:
            print(f"   - {col}: {score}")
        print("   Check that they are built only from orders BEFORE the cutoff date.")
    return suspicious


def train_models():
    # 1. Prepare the customer-level ML dataset with the existing project pipeline.
    df = run_pipeline()

    # Connect to the local MLflow tracking server.
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Olist Customer Comeback")

    # 2. Separate the input features (X) from the target (y).
    missing = [c for c in FEATURE_COLUMNS + ["target"] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from the ML dataset: {missing}")
    if "target" in FEATURE_COLUMNS:
        raise ValueError("'target' must not be one of the feature columns.")

    X = df[FEATURE_COLUMNS].copy()
    y = df["target"].astype(int).copy()
    print(f"Customers: {len(y):,} | repeat buyers: {int(y.sum()):,} ({100 * y.mean():.2f}%)")

    # 3. Split into train and test sets. Stratification keeps the class proportions equal.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(y_train):,} ({int(y_train.sum())} repeat) | "
          f"Test: {len(y_test):,} ({int(y_test.sum())} repeat)")

    leakage_check(X_test, y_test)

    # 4. Train each model. The decision threshold is chosen on the training data only,
    #    using cross-validated predictions, so the test set stays untouched.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, trained_models, thresholds = [], {}, {}


    run_ids = {}

    for name, model in build_models(y_train).items():

        with mlflow.start_run(run_name=name) as run:

            # Log basic training information.
            mlflow.log_params({
                "model_name": name,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "number_of_features": len(FEATURE_COLUMNS),
                "training_rows": len(y_train),
            })

            # Log simple model parameters.
            model_params = {
                key: str(value)[:500]
                for key, value in model.get_params(deep=True).items()
                if isinstance(value, (str, int, float, bool))
                or value is None
            }
            mlflow.log_params(model_params)

            # Choose the decision threshold using training data only.
            if name == "Dummy":
                threshold = 0.5
            else:
                cv_probabilities = cross_val_predict(
                    model, X_train, y_train, cv=cv, method="predict_proba"
                )[:, 1]
                threshold = best_f1_threshold(y_train, cv_probabilities)

            # Train and evaluate the model.
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= threshold).astype(int)

            # Calculate evaluation metrics.
            metrics = {
                "PR-AUC": average_precision_score(y_test, probabilities),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1-score": f1_score(y_test, predictions, zero_division=0),
                "Threshold": threshold,
            }

            results.append({"Model": name, **metrics})
            trained_models[name] = model
            thresholds[name] = threshold

            # Log evaluation metrics and the trained model.
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                model,
                name="trained_model",
                serialization_format="cloudpickle"
            )

            run_ids[name] = run.info.run_id

    # 5. Put the results in a table, best PR-AUC first, and save it.
    results_df = (
        pd.DataFrame(results)
        .sort_values(by="PR-AUC", ascending=False)
        .reset_index(drop=True)
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Log the comparison report to every model run
    client = mlflow.tracking.MlflowClient()

    for run_id in run_ids.values():
        client.log_artifact(
            run_id,
            str(REPORTS_DIR / "model_comparison.csv")
        )


    print("\nModel comparison (test set):")
    print(results_df.round(3).to_string(index=False))
    print(f"\nBaseline PR-AUC is about the repeat rate ({y_test.mean():.3f}); "
          "a useful model must beat it clearly.")
    print(f"Results saved to: {REPORTS_DIR / 'model_comparison.csv'}")

    # 6. Save the best real model (not the dummy) for the dashboard and the API.
    real_models = results_df[results_df["Model"] != "Dummy"]
    best_name = real_models.iloc[0]["Model"]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": trained_models[best_name],
            "name": best_name,
            "threshold": thresholds[best_name],
            "features": FEATURE_COLUMNS,
        },
        MODELS_DIR / "best_model.joblib",
    )

    # Also save the final best-model artifact in its MLflow run.
    client.log_artifact(
        run_ids[best_name],
        str(MODELS_DIR / "best_model.joblib")
    )


    print(f"Best model: {best_name} -> saved to {MODELS_DIR / 'best_model.joblib'}")

    return results_df, trained_models


if __name__ == "__main__":
    train_models()