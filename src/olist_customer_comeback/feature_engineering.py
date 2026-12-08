import numpy as np
import pandas as pd

# End of the observation window (last day we look at for features)
OBSERVATION_END = pd.Timestamp("2018-03-31 23:59:59")

# The columns the model will use as inputs
FEATURE_COLUMNS = [
    "total_orders", "delivered_orders", "canceled_orders", "recency",
    "total_spending", "avg_order_value",
    "is_repeat_customer", "cancel_rate", "days_between_first_last",
    "days_since_first_purchase", "log_total_spending", "log_avg_order_value",
]


def add_features(df):
    df = df.copy()
    # 1 if the customer bought more than once in the window, else 0
    df["is_repeat_customer"] = (df["total_orders"] > 1).astype(int)
    # share of canceled orders
    df["cancel_rate"] = df["canceled_orders"] / df["total_orders"]
    # days between first and last purchase
    df["days_between_first_last"] = (df["last_purchase"] - df["first_purchase"]).dt.days
    # days since the customer's first purchase
    df["days_since_first_purchase"] = (OBSERVATION_END - df["first_purchase"]).dt.days
    # log of spending: reduces the effect of very large values
    df["log_total_spending"] = np.log1p(df["total_spending"])
    df["log_avg_order_value"] = np.log1p(df["avg_order_value"])
    return df