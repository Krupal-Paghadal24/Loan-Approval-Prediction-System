import pandas as pd
from .model_loader import LABEL_ENCODERS, FEATURE_COLUMNS

def preprocess_input(input_data: dict) -> pd.DataFrame:
    df = pd.DataFrame([input_data])

    # Feature engineering (MUST MATCH TRAINING)
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

    # Encode categorical columns
    for col, encoder in LABEL_ENCODERS.items():
        df[col] = encoder.transform(df[col])

    # Remove non-features
    if "model_name" in df.columns:
        df.drop(columns=["model_name"], inplace=True)

    # Enforce exact training order
    df = df[FEATURE_COLUMNS]

    return df
