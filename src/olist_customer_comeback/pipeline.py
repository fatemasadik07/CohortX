"""Data preparation: raw CSV files -> one ML-ready table (one row per customer).

Run from the project root:
    python -m olist_customer_comeback.pipeline
"""
from .feature_engineering import build_dataset
from .paths import ML_DATA_PATH


def run_pipeline(save=True):
    """Build the dataset. If save=True, also write it to data/ml_dataset/first_order_dataset.csv."""
    df = build_dataset()
    if save:
        ML_DATA_PATH.mkdir(parents=True, exist_ok=True)
        df.to_csv(ML_DATA_PATH / "first_order_dataset.csv", index=False)
        print("Saved to:", ML_DATA_PATH / "first_order_dataset.csv")
    return df


if __name__ == "__main__":
    run_pipeline()
