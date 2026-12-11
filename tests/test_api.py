
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api.main as api


@pytest.fixture
def client(monkeypatch):
    """Create a test client with a mocked model."""

    mock_model = MagicMock()
    mock_model.classes_ = [0, 1]
    mock_model.predict_proba.return_value = [[0.8, 0.2]]

    monkeypatch.setattr(api, "model", mock_model)
    monkeypatch.setattr(api, "model_name", "Test Model")
    monkeypatch.setattr(api, "threshold", 0.5)

    return TestClient(api.app)


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to Olist Customer Comeback API",
        "docs": "/docs"
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200


def test_model_info_endpoint(client):
    response = client.get("/model-info")

    assert response.status_code == 200


def test_predict_endpoint(client):
    payload = {
        "total_orders": 3,
        "delivered_orders": 3,
        "canceled_orders": 0,
        "recency": 30,
        "total_spending": 300.0,
        "avg_order_value": 100.0,
        "avg_review_score": 4.5,
        "total_items": 5,
        "avg_items_per_order": 1.67,
        "avg_freight_value": 15.0,
        "avg_payment_value": 100.0,
        "payment_installments": 2,
        "avg_delivery_days": 10.0,
        "avg_estimated_delivery_days": 12.0,
        "late_delivery_rate": 0.1,
        "review_response_rate": 0.9,
        "avg_review_comment_length": 20.0,
        "total_payments": 3,
        "total_reviews": 2,
        "avg_item_price": 50.0,
        "avg_product_weight": 500.0,
        "avg_product_volume": 1000.0,
        "log_avg_delivery_days": 2.4,
        "is_repeat_customer": 1,
        "cancel_rate": 0.0,
        "days_between_first_last": 150,
        "days_since_first_purchase": 400,
        "log_total_spending": 5.7,
        "log_avg_order_value": 4.6,
        "min_review_score": 3.0,
        "low_review_share": 0.1,
        "avg_delay_days": 1.0,
        "avg_freight_share": 0.15,
        "avg_installments": 2.0,
        "credit_card_share": 0.8,
    }

    response = client.post("/predict", json=payload)

    print("Status code:", response.status_code)
    print("Response body:", response.text)

    assert response.status_code == 200
    assert "prediction" in response.json()
    assert "comeback_probability" in response.json()
    assert "prediction_label" in response.json()


def test_predict_rejects_invalid_input(client):
    response = client.post("/predict", json={})

    assert response.status_code == 422
