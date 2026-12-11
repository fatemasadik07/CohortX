import pandas as pd
import pytest

from olist_customer_comeback.feature_engineering import (
    ALL_FEATURES, WINDOW, build_dataset_from_tables, time_split,
)

D = pd.Timestamp("2017-03-01 10:00:00")   # a normal first-order date


def make_tables(rows):
    """rows = (order_id, customer_id, unique_id, status, purchase_timestamp)"""
    orders = pd.DataFrame([{
        "order_id": o, "customer_id": c, "order_status": s,
        "order_purchase_timestamp": str(t), "order_approved_at": str(t),
        "order_delivered_carrier_date": str(t + pd.Timedelta(days=2)),
        "order_delivered_customer_date": str(t + pd.Timedelta(days=9)),
        "order_estimated_delivery_date": str(t + pd.Timedelta(days=15)),
    } for o, c, u, s, t in rows])
    customers = pd.DataFrame({
        "customer_id": [r[1] for r in rows],
        "customer_unique_id": [r[2] for r in rows],
        "customer_state": "SP",
    })
    ids = [r[0] for r in rows]
    items = pd.DataFrame({"order_id": ids, "order_item_id": 1, "product_id": "p1", "price": 10.0})
    payments = pd.DataFrame({"order_id": ids, "payment_sequential": 1,
                             "payment_type": "credit_card", "payment_installments": 1})
    reviews = pd.DataFrame({"order_id": ids, "review_score": 5})
    products = pd.DataFrame({"product_id": ["p1"], "product_category_name": ["cat_pt"]})
    translation = pd.DataFrame({"product_category_name": ["cat_pt"],
                                "product_category_name_english": ["cat_en"]})
    return orders, customers, items, payments, reviews, products, translation


def run(rows):
    return build_dataset_from_tables(*make_tables(rows)).set_index("customer_unique_id")


def test_first_order_is_the_earliest_valid_one():
    df = run([
        ("o1", "c1", "u1", "canceled", D),                          # canceled -> ignored
        ("o2", "c2", "u1", "delivered", D + pd.Timedelta(days=3)),  # this is the first valid order
    ])
    assert df.loc["u1", "order_purchase_timestamp"] == D + pd.Timedelta(days=3)


def test_uses_customer_unique_id_not_customer_id():
    df = run([
        ("o1", "c1", "u1", "delivered", D),
        ("o2", "c2", "u1", "delivered", D + pd.Timedelta(days=30)),  # same person, new customer_id
    ])
    assert len(df) == 1 and df.loc["u1", "target"] == 1


@pytest.mark.parametrize("status", ["canceled", "unavailable"])
def test_invalid_later_orders_do_not_count(status):
    df = run([("o1", "c1", "u1", "delivered", D), ("o2", "c2", "u1", status, D + pd.Timedelta(days=30))])
    assert df.loc["u1", "target"] == 0


def test_same_day_order_does_not_count():
    df = run([("o1", "c1", "u1", "delivered", D), ("o2", "c2", "u1", "delivered", D + pd.Timedelta(hours=5))])
    assert df.loc["u1", "target"] == 0


def test_180_day_boundary():
    df = run([
        ("o1", "c1", "u1", "delivered", D),
        ("o2", "c2", "u1", "delivered", D + WINDOW),                        # exactly 180 days -> counts
        ("o3", "c3", "u2", "delivered", D),
        ("o4", "c4", "u2", "delivered", D + WINDOW + pd.Timedelta(seconds=1)),  # just after -> does not
    ])
    assert df.loc["u1", "target"] == 1
    assert df.loc["u2", "target"] == 0


def test_customers_outside_the_fair_period_are_excluded():
    df = run([
        ("o1", "c1", "u1", "delivered", pd.Timestamp("2016-10-01 10:00")),   # before Jan 2017
        ("o2", "c2", "u2", "delivered", pd.Timestamp("2018-06-01 10:00")),   # < 180 days before data end
        ("o3", "c3", "u3", "delivered", D),
    ])
    assert list(df.index) == ["u3"]


def test_features_do_not_use_later_orders():
    one = run([("o1", "c1", "u1", "delivered", D)])
    two = run([("o1", "c1", "u1", "delivered", D), ("o2", "c2", "u1", "delivered", D + pd.Timedelta(days=20))])
    pd.testing.assert_series_equal(one.loc["u1", ALL_FEATURES], two.loc["u1", ALL_FEATURES])


def test_time_split_is_chronological_and_purged():
    dates = pd.date_range("2017-01-01", periods=400, freq="D")
    df = pd.DataFrame({"order_purchase_timestamp": dates, "target": 0})
    train, test = time_split(df)
    split_date = test["order_purchase_timestamp"].min()
    assert train["order_purchase_timestamp"].max() < split_date - WINDOW + pd.Timedelta(days=1)
    assert train["order_purchase_timestamp"].max() < test["order_purchase_timestamp"].min()
