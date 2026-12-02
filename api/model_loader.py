import pickle
from pathlib import Path

# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BASE_DIR / "ml" / "model"

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------
def load_models():
    """
    Load trained ML models.
    """
    with open(ARTIFACTS_DIR / "loan_rf_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    with open(ARTIFACTS_DIR / "loan_model_LG.pkl", "rb") as f:
        lg_model = pickle.load(f)

    return {
        "rf": rf_model,
        "lg": lg_model
    }

# -------------------------------------------------
# LOAD PREPROCESSING ARTIFACTS
# -------------------------------------------------
def load_preprocessing():
    """
    Load shared preprocessing objects.
    """
    with open(ARTIFACTS_DIR / "label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)

    with open(ARTIFACTS_DIR / "feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)

    with open(ARTIFACTS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open(ARTIFACTS_DIR / "target_encoder.pkl", "rb") as f:
        target_encoder = pickle.load(f)

    return label_encoders, feature_columns, scaler, target_encoder

# -------------------------------------------------
# LOAD EVERYTHING ONCE (PRODUCTION STYLE)
# -------------------------------------------------
MODELS = load_models()
LABEL_ENCODERS, FEATURE_COLUMNS, SCALER, TARGET_ENCODER = load_preprocessing()
