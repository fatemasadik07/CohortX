
import pandas as pd
import pytest


@pytest.fixture
def sample_ml_data():
    return pd.DataFrame({
        "customer_unique_id": ["C001", "C002"],
        "first_purchase": ["2017-01-01", "2017-03-01"],
        "last_purchase": ["2017-06-01", "2017-08-01"],
        "target": [1, 0],
        "total_orders": [3, 1],
        "delivered_orders": [3, 1],
        "canceled_orders": [0, 0],
        "recency": [30, 60],
        "total_spending": [300.0, 100.0],
        "avg_order_value": [100.0, 100.0],
    })
