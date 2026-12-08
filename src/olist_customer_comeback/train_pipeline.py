import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_engineering import FEATURE_COLUMNS
from .paths import REPORTS_DIR
from .pipeline import run_pipeline


def train_models():
    # 1. Prepare the customer-level ML dataset using the existing project pipeline.
    df = run_pipeline()

    # 2. Separate the input features (X) from the target (y).
    X = df[FEATURE_COLUMNS].copy()
    y = df["target"].astype(int).copy()

    # 3. Split the data into training and testing sets.
    # Stratification keeps the target class proportions similar in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 4. Define the models.
    models = {
        "Dummy": make_pipeline(
            SimpleImputer(strategy="median"),
            DummyClassifier(strategy="most_frequent"),
        ),
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    }

    # 5. Train each model and calculate its evaluation scores.
    results = []
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1-score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "PR-AUC": average_precision_score(
                    y_test, probabilities
                ),
            }
        )

        trained_models[name] = model

    # 6. Put the results in a table, with the highest PR-AUC first.
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="PR-AUC", ascending=False
    ).reset_index(drop=True)

    # 7. Save the comparison table in the project's reports folder.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False,
    )

    print("\nModel comparison:")
    print(results_df.round(3).to_string(index=False))
    print(f"\nResults saved to: {REPORTS_DIR / 'model_comparison.csv'}")

    return results_df, trained_models


if __name__ == "__main__":
    train_models()
