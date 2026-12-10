from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
model_name = artifact["name"]
threshold = float(artifact["threshold"])
feature_columns = artifact["features"]


# --------------------------------------------------
# 3. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Olist Customer Comeback API",
    description="API for predicting customer comeback probability.",
    version="1.0.0",
)


# --------------------------------------------------
# 4. Request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):
    total_orders: float
    delivered_orders: float
    canceled_orders: float
    recency: float
    total_spending: float
    avg_order_value: float
    is_repeat_customer: float
    cancel_rate: float
    days_between_first_last: float
    days_since_first_purchase: float
    log_total_spending: float
    log_avg_order_value: float

    avg_review_score: float
    min_review_score: float
    low_review_share: float
    avg_delivery_days: float
    avg_delay_days: float
    late_delivery_rate: float
    avg_items_per_order: float
    avg_freight_share: float
    avg_installments: float
    credit_card_share: float
    log_avg_delivery_days: float


# --------------------------------------------------
# 5. Basic endpoints
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to Olist Customer Comeback API",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": model_name
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": model_name,
        "threshold": threshold,
        "number_of_features": len(feature_columns),
        "features": feature_columns
    }


# --------------------------------------------------
# 6. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    # Convert request into a dictionary
    customer_features = request.model_dump()

    # Arrange features in the exact training order
    X = pd.DataFrame(
        [[customer_features[col] for col in feature_columns]],
        columns=feature_columns
    )

    try:
        probabilities = model.predict_proba(X)[0]

        classes = list(model.classes_)

        if 1 not in classes:
            raise ValueError("Model does not contain class 1.")

        comeback_index = classes.index(1)

        comeback_probability = float(
            probabilities[comeback_index]
        )

        prediction = int(
            comeback_probability >= threshold
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    return {
        "prediction": prediction,
        "prediction_label": (
            "Likely to comeback"
            if prediction == 1
            else "Unlikely to comeback"
        ),
        "comeback_probability": round(
            comeback_probability, 4
        ),
        "threshold": threshold,
        "model_name": model_name
    }
