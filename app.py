"""FastAPI service for customer churn prediction."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict_model

# Model configuration
MODEL_PATH = Path(__file__).parent / "model.joblib"

# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn.",
    version="1.0.0",
)

# Load the model only once
try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    raise RuntimeError(f"Unable to load model: {exc}") from exc


# Input schema
class CustomerInput(BaseModel):
    CreditScore: int = Field(ge=300, le=850)
    Gender: Literal["Female", "Male"]
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=10)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


# Health check
@app.get("/health")
def health():
    return {"status": "OK", "model_loaded": model is not None}


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerInput):
    try:
        customer_data = customer.model_dump()

        prediction = predict_model(
            model,
            customer_data,
        )

        result = int(prediction[0])

        return {
            "prediction": result,
            "churn": "Yes" if result == 1 else "No",
            "message": (
                "Customer is likely to leave."
                if result == 1
                else "Customer is likely to stay."
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction error.",
        ) from exc
