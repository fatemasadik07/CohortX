from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. Project paths and model files
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

# Written by train_pipeline.py: one best model per feature set.
MODEL_FILES = {
    "checkout": "best_model_checkout.joblib",  # only information known when the order is placed
    "full": "best_model_full.joblib",          # also uses delivery and review information
}
DEFAULT_THRESHOLD = 0.5  # the training script scores precision/recall at 0.5

# Fields that only exist after delivery / review, needed by the "full" model.
AFTER_ORDER_FIELDS = ["delivery_days", "delay_days", "review_score"]


# --------------------------------------------------
# 2. Load trained models
# --------------------------------------------------

def load_models(models_dir: Path = MODELS_DIR) -> dict:
    """Load every saved model that exists. A missing file is skipped, not an error."""
    loaded = {}
    for feature_set, file_name in MODEL_FILES.items():
        path = models_dir / file_name
        if not path.exists():
            continue
        artifact = joblib.load(path)
        loaded[feature_set] = {
            "model": artifact["model"],
            "name": artifact["name"],
            "threshold": float(artifact.get("threshold", DEFAULT_THRESHOLD)),
            "features": list(artifact["features"]),
        }
    return loaded


MODELS = load_models()


def get_model(feature_set: str) -> dict:
    if feature_set not in MODEL_FILES:
        raise HTTPException(
            status_code=422,
            detail=f"feature_set must be one of: {', '.join(MODEL_FILES)}",
        )
    entry = MODELS.get(feature_set)
    if entry is None:
        raise HTTPException(
            status_code=503,
            detail=f"The '{feature_set}' model is not available. Run train_pipeline first.",
        )
    return entry


# --------------------------------------------------
# 3. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Olist Customer Comeback API",
    description="Predicts the probability that a new customer buys again within 180 days of their first order.",
    version="2.0.0",
)


# --------------------------------------------------
# 4. Request schema (first-order information)
# --------------------------------------------------

class PredictionRequest(BaseModel):
    # Known when the first order is placed
    n_items: float = Field(ge=0, description="Number of items in the first order")
    total_price: float = Field(ge=0, description="Total item price of the first order")
    payment_installments: float = Field(ge=0, description="Number of payment installments")
    category: str = Field(description="Product category (English name)")
    payment_type: str = Field(description="For example credit_card, boleto, voucher, debit_card")
    customer_state: str = Field(description="Brazilian state code, for example SP")

    # Only needed for feature_set=full (known after delivery and review)
    delivery_days: Optional[float] = None
    delay_days: Optional[float] = None
    review_score: Optional[float] = None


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
        "status": "healthy" if MODELS else "no model loaded",
        "model_loaded": bool(MODELS),
        "models": {fs: entry["name"] for fs, entry in MODELS.items()},
    }


@app.get("/model-info")
def model_info(feature_set: str = "checkout"):
    entry = get_model(feature_set)
    return {
        "feature_set": feature_set,
        "model_name": entry["name"],
        "threshold": entry["threshold"],
        "number_of_features": len(entry["features"]),
        "features": entry["features"],
    }


# --------------------------------------------------
# 6. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest, feature_set: str = "checkout"):
    entry = get_model(feature_set)
    model = entry["model"]
    threshold = entry["threshold"]
    feature_columns = entry["features"]

    customer_features = request.model_dump()

    missing = [
        col for col in feature_columns
        if col in AFTER_ORDER_FIELDS and customer_features.get(col) is None
    ]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"The '{feature_set}' model also needs: {', '.join(missing)}",
        )

    # Arrange features in the exact training order
    X = pd.DataFrame(
        [[customer_features[col] for col in feature_columns]],
        columns=feature_columns,
    )

    try:
        probabilities = model.predict_proba(X)[0]
        classes = list(model.classes_)

        if 1 not in classes:
            raise ValueError("Model does not contain class 1.")

        comeback_probability = float(probabilities[classes.index(1)])
        prediction = int(comeback_probability >= threshold)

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
        "comeback_probability": round(comeback_probability, 4),
        "threshold": threshold,
        "model_name": entry["name"],
        "feature_set": feature_set,
    }