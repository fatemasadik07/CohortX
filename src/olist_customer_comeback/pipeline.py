from olist_customer_comeback.dataset import read_ml_dataset
from olist_customer_comeback.data_cleaning import clean_ml_dataset
from olist_customer_comeback.feature_engineering import add_features
from olist_customer_comeback.paths import DATA_DIR, ML_DATA_PATH


def run_pipeline():
    df = read_ml_dataset()
    clean = clean_ml_dataset(df)
    featured = add_features(clean)

    cleaned_dir = DATA_DIR / "cleaned_data"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(cleaned_dir / "cleaned_data.csv", index=False)
    featured.to_csv(ML_DATA_PATH / "ml_features.csv", index=False)

    print("rows:", len(df), "->", len(featured))
    print("columns:", featured.shape[1])
    return featured


if __name__ == "__main__":
    run_pipeline()