import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api.main as api

CHECKOUT_FEATURES = [
    "n_items", "total_price", "payment_installments",
    "category", "payment_type", "customer_state",
]
FULL_FEATURES = [
    "n_items", "total_price", "payment_installments",
    "delivery_days", "delay_days", "review_score",
    "category", "payment_type", "customer_state",
]

CHECKOUT_PAYLOAD = {
    "n_items": 1,
    "total_price": 120.5,
    "payment_installments": 3,
    "category": "health_beauty",
    "payment_type": "credit_card",
    "customer_state": "SP",
}


def fake_entry(features, probability=0.2, name="Test Model"):
    model = MagicMock()
    model.classes_ = [0, 1]
    model.predict_proba.return_value = [[1 - probability, probability]]
    return {"model": model, "name": name, "threshold": 0.5, "features": features}


@pytest.fixture
def client(monkeypatch):
    """Test client with mocked models, so no model file is needed."""
    monkeypatch.setattr(api, "MODELS", {
        "checkout": fake_entry(CHECKOUT_FEATURES),
        "full": fake_entry(FULL_FEATURES, probability=0.7, name="Full Test Model"),
    })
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
    assert response.json()["model_loaded"] is True


def test_model_info_endpoint(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    body = response.json()
    assert body["feature_set"] == "checkout"
    assert body["number_of_features"] == len(CHECKOUT_FEATURES)


def test_predict_endpoint(client):
    response = client.post("/predict", json=CHECKOUT_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 0
    assert body["prediction_label"] == "Unlikely to comeback"
    assert body["comeback_probability"] == 0.2
    assert body["feature_set"] == "checkout"


def test_predict_above_threshold_is_positive(client):
    payload = {**CHECKOUT_PAYLOAD, "delivery_days": 8, "delay_days": -2, "review_score": 5}
    response = client.post("/predict?feature_set=full", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["prediction_label"] == "Likely to comeback"


def test_full_model_needs_delivery_and_review_fields(client):
    response = client.post("/predict?feature_set=full", json=CHECKOUT_PAYLOAD)

    assert response.status_code == 422


def test_predict_rejects_invalid_input(client):
    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_unknown_feature_set_is_rejected(client):
    response = client.post("/predict?feature_set=nope", json=CHECKOUT_PAYLOAD)

    assert response.status_code == 422


def test_missing_model_returns_503(monkeypatch):
    monkeypatch.setattr(api, "MODELS", {})
    client = TestClient(api.app)

    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/predict", json=CHECKOUT_PAYLOAD).status_code == 503


@pytest.mark.skipif(
    not (api.MODELS_DIR / api.MODEL_FILES["checkout"]).exists(),
    reason="trained model not found; run train_pipeline first",
)
def test_real_saved_model_scores_a_customer(monkeypatch):
    """Uses the real saved model, so a mismatch with the training features is caught."""
    monkeypatch.setattr(api, "MODELS", api.load_models())
    client = TestClient(api.app)

    response = client.post("/predict", json=CHECKOUT_PAYLOAD)

    assert response.status_code == 200
    assert 0.0 <= response.json()["comeback_probability"] <= 1.0