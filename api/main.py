from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import LoanApplication
from .predict import predict_loan

app = FastAPI(
    title="Loan Approval Prediction API",
    description="Predict loan approval using ML models (RF / Logistic Regression)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "Loan Approval API is running"
    }

@app.post("/predict")
def predict(application: LoanApplication):
    try:
        result = predict_loan(application.dict())
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error during prediction"
        )
