from pydantic import BaseModel, Field
from typing import Literal


class LoanApplication(BaseModel):
    """
    Input schema for loan approval prediction.
    Matches training feature set exactly.
    """

    # Categorical
    Gender: Literal["Male", "Female"]
    Married: Literal["Yes", "No"]
    Dependents: Literal["0", "1", "2", "3+"]
    Education: Literal["Graduate", "Not Graduate"]
    Self_Employed: Literal["Yes", "No"]
    Property_Area: Literal["Urban", "Semiurban", "Rural"]

    # Numerical
    ApplicantIncome: float = Field(..., gt=0)
    CoapplicantIncome: float = Field(..., ge=0)
    LoanAmount: float = Field(..., gt=0)
    Loan_Amount_Term: float = Field(..., gt=0)
    Credit_History: int = Field(..., ge=0, le=1)

    # Model selector
    model_name: Literal["rf", "lg"] = "rf"

    class Config:
        schema_extra = {
            "example": {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 5000,
                "CoapplicantIncome": 2000,
                "LoanAmount": 150,
                "Loan_Amount_Term": 360,
                "Credit_History": 1,
                "Property_Area": "Urban",
                "model_name": "rf"
            }
        }
