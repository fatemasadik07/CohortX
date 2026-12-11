"""Feature engineering for the question:

    After a customer's FIRST order, do they buy again within 180 days?

This follows the instructor's notebook:
  1. clean the tables
  2. keep valid orders only (not canceled / unavailable)
  3. take each customer's first valid order
  4. build the target (1 = came back within 180 days, 0 = did not)
  5. build features from the FIRST order only
"""
import pandas as pd

from .dataset import (
    read_category_name_translation,
    read_customers,
    read_order_items,
    read_order_payments,
    read_order_reviews,
    read_orders,
    read_products,
)

# ---- settings (same as the instructor's notebook) ----
DATA_START = pd.Timestamp("2017-01-01")   # 2016 has almost no data
DATA_END = pd.Timestamp("2018-09-01")     # the data really ends in Aug 2018
WINDOW_DAYS = 180
WINDOW = pd.Timedelta(days=WINDOW_DAYS)
INVALID_STATUSES = ["canceled", "unavailable"]

# ---- features ----
CHECKOUT_NUM = ["n_items", "total_price", "payment_installments"]  # known when the order is placed
DELIVERY_NUM = ["delivery_days", "delay_days"]                     # known only after delivery
REVIEW_NUM = ["review_score"]                                      # known only after the review
CAT_FEATURES = ["category", "payment_type", "customer_state"]

# The instructor's full feature set
NUM_FEATURES = CHECKOUT_NUM + DELIVERY_NUM + REVIEW_NUM
# A stricter set: only what is known when the first order is placed
CHECKOUT_FEATURES = CHECKOUT_NUM + CAT_FEATURES
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

DATE_COLS = [
    "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
    "order_delivered_customer_date", "order_estimated_delivery_date",
]


def clean_tables(orders, customers, reviews, products, translation):
    """Fix dates, add the real customer id, remove impossible dates, translate categories."""
    orders = orders.copy()
    for col in DATE_COLS:
        orders[col] = pd.to_datetime(orders[col])

    # customer_id changes with every order; customer_unique_id is the real person
    orders = orders.merge(
        customers[["customer_id", "customer_unique_id", "customer_state"]],
        on="customer_id", how="left",
    )

    # delivered before the carrier picked it up is impossible -> remove that date only
    wrong = orders["order_delivered_customer_date"] < orders["order_delivered_carrier_date"]
    orders.loc[wrong, "order_delivered_customer_date"] = pd.NaT

    # some orders have several reviews -> keep one
    reviews = reviews.drop_duplicates("order_id", keep="last")

    # English category names, missing -> "unknown"
    products = products.merge(translation, on="product_category_name", how="left")
    products["category"] = products["product_category_name_english"].fillna("unknown")
    return orders, reviews, products


def build_first_order_table(orders):
    """One row per customer: their first valid order + the 180-day target."""
    valid = orders[~orders["order_status"].isin(INVALID_STATUSES)].copy()
    valid = valid.sort_values(["order_purchase_timestamp", "order_id"])

    # first valid order of every customer
    first = valid.drop_duplicates("customer_unique_id", keep="first").copy()

    # keep customers who can be judged fairly
    first = first[
        (first["order_purchase_timestamp"] >= DATA_START)
        & (first["order_purchase_timestamp"] <= DATA_END - WINDOW)
    ]

    # next to every valid order, the date of that customer's first valid order
    valid["first_date"] = valid.groupby("customer_unique_id")["order_purchase_timestamp"].transform("min")

    # a return = a LATER DAY (same day = same basket) AND within 180 days
    later_day = valid["order_purchase_timestamp"].dt.normalize() > valid["first_date"].dt.normalize()
    within_window = valid["order_purchase_timestamp"] <= valid["first_date"] + WINDOW
    came_back = valid.loc[later_day & within_window, "customer_unique_id"].unique()

    first["target"] = first["customer_unique_id"].isin(came_back).astype(int)
    return first


def add_first_order_features(first, items, payments, reviews, products):
    """Add features that come from the FIRST order only."""
    n_before = len(first)

    # delivery features
    first["delivery_days"] = (first["order_delivered_customer_date"] - first["order_purchase_timestamp"]).dt.days
    first["delay_days"] = (first["order_delivered_customer_date"] - first["order_estimated_delivery_date"]).dt.days

    # basket features
    basket = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"), total_price=("price", "sum")
    ).reset_index()
    first = first.merge(basket, on="order_id", how="left")

    # category of the first item
    first_item = items[items["order_item_id"] == 1][["order_id", "product_id"]]
    first_item = first_item.merge(products[["product_id", "category"]], on="product_id", how="left")
    first = first.merge(first_item[["order_id", "category"]], on="order_id", how="left")

    # payment type and installments (first payment of the order)
    main_payment = payments[payments["payment_sequential"] == 1][
        ["order_id", "payment_type", "payment_installments"]
    ]
    first = first.merge(main_payment, on="order_id", how="left")

    # review score of the first order
    first = first.merge(reviews[["order_id", "review_score"]], on="order_id", how="left")

    assert len(first) == n_before, "A merge created duplicate rows. Check the key columns."
    return first


def build_dataset_from_tables(orders, customers, items, payments, reviews, products, translation):
    orders, reviews, products = clean_tables(orders, customers, reviews, products, translation)
    first = build_first_order_table(orders)
    first = add_first_order_features(first, items, payments, reviews, products)
    columns = ["customer_unique_id", "order_purchase_timestamp"] + ALL_FEATURES + ["target"]
    return first[columns].reset_index(drop=True)


def build_dataset():
    """Read the raw CSV files and return the ML dataset (one row per customer)."""
    df = build_dataset_from_tables(
        read_orders(), read_customers(), read_order_items(), read_order_payments(),
        read_order_reviews(), read_products(), read_category_name_translation(),
    )
    print(f"customers: {len(df):,} | repeat buyers: {int(df['target'].sum()):,} "
          f"({df['target'].mean():.2%})")
    return df


def time_split(df, test_share=0.2, purge=True):
    """Chronological split: oldest customers -> train, newest -> test.

    purge=True removes train customers whose first order is less than 180 days before the
    split date. Their 'did they come back?' answer is only known after the test period starts,
    so using them would let the training labels peek into the test period.
    """
    split_date = df["order_purchase_timestamp"].quantile(1 - test_share)
    train = df[df["order_purchase_timestamp"] < (split_date - WINDOW if purge else split_date)]
    test = df[df["order_purchase_timestamp"] >= split_date]
    return train, test
