
import pandas as pd
import numpy as np

from olist_customer_comeback.feature_engineering import (
    build_extra_features,
    add_features,
)


def test_build_extra_features_returns_dataframe():
    customers = pd.DataFrame({
        "customer_id": ["C001"],
        "customer_unique_id": ["U001"],
    })

    orders = pd.DataFrame({
        "order_id": ["O001"],
        "customer_id": ["C001"],
        "order_purchase_timestamp": ["2018-01-01"],
        "order_delivered_customer_date": ["2018-01-05"],
        "order_estimated_delivery_date": ["2018-01-06"],
        "order_status": ["delivered"],
    })

    order_items = pd.DataFrame({
        "order_id": ["O001"],
        "order_item_id": [1],
        "price": [100.0],
        "freight_value": [10.0],
    })

    order_payments = pd.DataFrame({
        "order_id": ["O001"],
        "payment_installments": [2],
        "payment_type": ["credit_card"],
    })

    order_reviews = pd.DataFrame({
        "order_id": ["O001"],
        "review_creation_date": ["2018-01-10"],
        "review_score": [5],
    })

    result = build_extra_features(
        customers,
        orders,
        order_items,
        order_payments,
        order_reviews,
    )

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    assert "customer_unique_id" in result.columns


def test_extra_features_calculations():
    customers = pd.DataFrame({
        "customer_id": ["C001"],
        "customer_unique_id": ["U001"],
    })

    orders = pd.DataFrame({
        "order_id": ["O001"],
        "customer_id": ["C001"],
        "order_purchase_timestamp": ["2018-01-01"],
        "order_delivered_customer_date": ["2018-01-05"],
        "order_estimated_delivery_date": ["2018-01-04"],
        "order_status": ["delivered"],
    })

    order_items = pd.DataFrame({
        "order_id": ["O001"],
        "order_item_id": [1],
        "price": [100.0],
        "freight_value": [10.0],
    })

    order_payments = pd.DataFrame({
        "order_id": ["O001"],
        "payment_installments": [2],
        "payment_type": ["credit_card"],
    })

    order_reviews = pd.DataFrame({
        "order_id": ["O001"],
        "review_creation_date": ["2018-01-10"],
        "review_score": [5],
    })

    result = build_extra_features(
        customers,
        orders,
        order_items,
        order_payments,
        order_reviews,
    )

    row = result.iloc[0]

    assert row["avg_review_score"] == 5
    assert row["avg_delivery_days"] == 4
    assert row["avg_items_per_order"] == 1
    assert row["avg_installments"] == 2
    assert row["credit_card_share"] == 1


def test_orders_after_cutoff_are_excluded():
    customers = pd.DataFrame({
        "customer_id": ["C001"],
        "customer_unique_id": ["U001"],
    })

    orders = pd.DataFrame({
        "order_id": ["O001"],
        "customer_id": ["C001"],
        "order_purchase_timestamp": ["2018-04-01"],
        "order_delivered_customer_date": ["2018-04-05"],
        "order_estimated_delivery_date": ["2018-04-06"],
        "order_status": ["delivered"],
    })

    order_items = pd.DataFrame({
        "order_id": ["O001"],
        "order_item_id": [1],
        "price": [100.0],
        "freight_value": [10.0],
    })

    order_payments = pd.DataFrame({
        "order_id": ["O001"],
        "payment_installments": [2],
        "payment_type": ["credit_card"],
    })

    order_reviews = pd.DataFrame({
        "order_id": ["O001"],
        "review_creation_date": ["2018-04-10"],
        "review_score": [5],
    })

    result = build_extra_features(
        customers,
        orders,
        order_items,
        order_payments,
        order_reviews,
    )

    assert result.empty


def test_add_features_creates_expected_columns(monkeypatch):
    import olist_customer_comeback.feature_engineering as fe

    base_data = pd.DataFrame({
        "customer_unique_id": ["U001"],
        "first_purchase": [pd.Timestamp("2017-01-01")],
        "last_purchase": [pd.Timestamp("2017-06-01")],
        "total_orders": [3],
        "delivered_orders": [3],
        "canceled_orders": [0],
        "recency": [30],
        "total_spending": [300.0],
        "avg_order_value": [100.0],
    })

    extra_features = pd.DataFrame({
        "customer_unique_id": ["U001"],
        "avg_review_score": [5.0],
        "min_review_score": [5.0],
        "low_review_share": [0.0],
        "avg_delivery_days": [4.0],
        "avg_delay_days": [0.0],
        "late_delivery_rate": [0.0],
        "avg_items_per_order": [1.0],
        "avg_freight_share": [0.1],
        "avg_installments": [2.0],
        "credit_card_share": [1.0],
    })

    monkeypatch.setattr(
        fe,
        "build_extra_features",
        lambda *args, **kwargs: extra_features,
    )

    result = add_features(base_data)

    expected_columns = [
        "is_repeat_customer",
        "cancel_rate",
        "days_between_first_last",
        "days_since_first_purchase",
        "log_total_spending",
        "log_avg_order_value",
        "log_avg_delivery_days",
    ]

    for column in expected_columns:
        assert column in result.columns

    assert result.loc[0, "is_repeat_customer"] == 1
    assert result.loc[0, "cancel_rate"] == 0
    assert np.isclose(result.loc[0, "log_total_spending"], np.log1p(300))
