from contextlib import asynccontextmanager
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ml_model = {}

# Friendly names shown on the page for each model feature
FEATURE_LABELS = {
    "person_age": "Age",
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan as a share of income",
    "cb_person_default_on_file": "Prior default on file",
    "cb_person_cred_hist_length": "Credit history length",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the server starts
    ml_model["model"] = joblib.load("credit_risk_model.pkl")
    ml_model["threshold"] = float(joblib.load("best_threshold.pkl"))
    yield
    ml_model.clear()


app = FastAPI(title="Credit Risk Assessment", lifespan=lifespan)


# The inputs the user provides. Impossible values are rejected with a 422 error.
class LoanApplication(BaseModel):
    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: float = Field(ge=0, le=60)
    loan_intent: Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                         "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float = Field(ge=0, le=40)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=60)


def explain(input_df: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Return the features that moved this prediction the most (SHAP values)."""
    totals = dict.fromkeys(FEATURE_LABELS, 0.0)
    folds = ml_model["model"].calibrated_classifiers_

    # The calibrated model is an average of 5 pipelines, so average their SHAP values
    for fold in folds:
        preprocessor = fold.estimator.named_steps["preprocessor"]
        booster = fold.estimator.named_steps["classifier"].get_booster()
        row = np.asarray(preprocessor.transform(input_df), dtype=float)

        # pred_contribs=True makes XGBoost return SHAP values (last one is the base value)
        shap_values = booster.predict(xgb.DMatrix(row), pred_contribs=True,
                                      validate_features=False)[0][:-1]

        # "cat__loan_grade_A", "cat__loan_grade_B"... are added up into "loan_grade"
        for name, value in zip(preprocessor.get_feature_names_out(), shap_values):
            column = name.split("__", 1)[1]
            if name.startswith("cat__"):
                column = column.rsplit("_", 1)[0]
            totals[column] += float(value) / len(folds)

    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    return [
        {
            "feature": FEATURE_LABELS[column],
            "impact": round(value, 3),
            "direction": "raises risk" if value > 0 else "lowers risk",
        }
        for column, value in ranked[:top_n]
    ]


@app.post("/predict")
def predict(data: LoanApplication):
    row = data.model_dump()
    # Always calculated here, so it can never disagree with income and loan amount
    row["loan_percent_income"] = round(data.loan_amnt / data.person_income, 2)
    input_df = pd.DataFrame([row])

    probability = float(ml_model["model"].predict_proba(input_df)[0, 1])
    prediction = int(probability >= ml_model["threshold"])

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": ml_model["threshold"],
        "Result": "High Risk" if prediction == 1 else "Low Risk",
        "reasons": explain(input_df),
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
