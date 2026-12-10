import numpy as np
import pandas as pd

from .dataset import (
    read_customers,
    read_order_items,
    read_order_payments,
    read_order_reviews,
    read_orders,
)

OBSERVATION_END = pd.Timestamp("2018-03-31 23:59:59")

EXTRA_FEATURES = [
    "avg_review_score", "min_review_score", "low_review_share",
    "avg_delivery_days", "avg_delay_days", "late_delivery_rate",
    "avg_items_per_order", "avg_freight_share",
    "avg_installments", "credit_card_share",
]

FEATURE_COLUMNS = [
    "total_orders", "delivered_orders", "canceled_orders", "recency",
    "total_spending", "avg_order_value",
    "is_repeat_customer", "cancel_rate", "days_between_first_last",
    "days_since_first_purchase", "log_total_spending", "log_avg_order_value",
] + EXTRA_FEATURES + ["log_avg_delivery_days"]

def build_extra_features(customers, orders, order_items, order_payments,
                         order_reviews, cutoff=OBSERVATION_END):
    """Customer-level review, delivery, freight and payment features.

    Uses ONLY information that was known on the cutoff date:
      - orders placed after the cutoff are ignored
      - deliveries completed after the cutoff are treated as "not delivered yet"
      - reviews written after the cutoff are ignored
    """
    o = orders.merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left"
    )
    for col in ["order_purchase_timestamp", "order_delivered_customer_date",
                "order_estimated_delivery_date"]:
        o[col] = pd.to_datetime(o[col], errors="coerce")
    o = o[(o.order_purchase_timestamp <= cutoff) & (o.order_status != "canceled")].copy()

    delivered = o.order_delivered_customer_date.where(
        o.order_delivered_customer_date <= cutoff
    )
    o["delivery_days"] = (delivered - o.order_purchase_timestamp).dt.days
    o["delay_days"] = (delivered - o.order_estimated_delivery_date).dt.days
    o["is_late"] = (o.delay_days > 0).astype(float).where(o.delay_days.notna())

    reviews = order_reviews.copy()
    reviews["review_creation_date"] = pd.to_datetime(
        reviews["review_creation_date"], errors="coerce"
    )
    reviews = reviews[reviews.review_creation_date <= cutoff]
    review_score = reviews.groupby("order_id").review_score.mean().rename("review_score")
    o = o.merge(review_score, on="order_id", how="left")
    o["low_review"] = (o.review_score <= 2).astype(float).where(o.review_score.notna())

    items = order_items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        items_value=("price", "sum"),
        freight=("freight_value", "sum"),
    )
    total = (items.items_value + items.freight).replace(0, np.nan)
    items["freight_share"] = items.freight / total
    o = o.merge(items[["n_items", "freight_share"]], on="order_id", how="left")

    pay = order_payments.groupby("order_id").agg(
        installments=("payment_installments", "max"),
        credit_card=("payment_type", lambda s: float((s == "credit_card").any())),
    )
    o = o.merge(pay, on="order_id", how="left")

    return o.groupby("customer_unique_id").agg(
        avg_review_score=("review_score", "mean"),
        min_review_score=("review_score", "min"),
        low_review_share=("low_review", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        avg_delay_days=("delay_days", "mean"),
        late_delivery_rate=("is_late", "mean"),
        avg_items_per_order=("n_items", "mean"),
        avg_freight_share=("freight_share", "mean"),
        avg_installments=("installments", "mean"),
        credit_card_share=("credit_card", "mean"),
    ).reset_index()


def add_features(df):
    df = df.copy()
    df["is_repeat_customer"] = (df["total_orders"] > 1).astype(int)
    df["cancel_rate"] = df["canceled_orders"] / df["total_orders"]
    df["days_between_first_last"] = (df["last_purchase"] - df["first_purchase"]).dt.days
    df["days_since_first_purchase"] = (OBSERVATION_END - df["first_purchase"]).dt.days
    df["log_total_spending"] = np.log1p(df["total_spending"])
    df["log_avg_order_value"] = np.log1p(df["avg_order_value"])

    extra = build_extra_features(
        read_customers(), read_orders(), read_order_items(),
        read_order_payments(), read_order_reviews(),
    )
    df = df.merge(extra, on="customer_unique_id", how="left")

    df["log_avg_delivery_days"] = np.log1p(df["avg_delivery_days"].clip(lower=0))
    return df