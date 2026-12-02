import numpy as np
from .model_loader import MODELS, SCALER, TARGET_ENCODER
from .preprocess import preprocess_input

def predict_loan(input_data: dict):
    model_name = input_data.get("model_name", "rf")

    if model_name not in MODELS:
        raise ValueError("Invalid model selected")

    model = MODELS[model_name]

    X = preprocess_input(input_data)

    # Scale ONLY for Logistic Regression
    if model_name == "lg":
        X = SCALER.transform(X)

    raw_prediction = model.predict(X)[0]  # 0 or 1
    prediction = int(raw_prediction)

    label = TARGET_ENCODER.inverse_transform([prediction])[0]

    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(np.max(model.predict_proba(X)))

    return {
        "model_used": model_name.upper(),
        "prediction": prediction,
        "result": "Approved" if label == "Y" else "Rejected",
        "confidence": probability
    }
