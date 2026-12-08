import pandas as pd


def fix_types(df):
    df = df.copy()
    df["first_purchase"] = pd.to_datetime(df["first_purchase"])
    df["last_purchase"] = pd.to_datetime(df["last_purchase"])
    return df


def remove_duplicates(df):
    df = df.drop_duplicates(subset="customer_unique_id")
    return df.reset_index(drop=True)


def handle_missing(df):
    df = df.dropna(subset=["customer_unique_id", "first_purchase", "last_purchase", "target"])
    return df.reset_index(drop=True)


def remove_invalid_values(df):
    numbers = ["total_orders", "delivered_orders", "canceled_orders",
               "recency", "total_spending", "avg_order_value"]
    ok = (df[numbers] >= 0).all(axis=1) & (df["last_purchase"] >= df["first_purchase"])
    return df[ok].reset_index(drop=True)


def clean_ml_dataset(df):
    df = fix_types(df)
    df = remove_duplicates(df)
    df = handle_missing(df)
    df = remove_invalid_values(df)
    return df