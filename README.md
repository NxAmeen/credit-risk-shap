# Credit Risk Assessment with SHAP

A machine learning web app that predicts whether a loan applicant is likely to default, and shows the main reasons behind each prediction.

**Repository:** https://github.com/NxAmeen/credit-risk-shap

![The app showing a high-risk result with its main reasons](docs/app.png)

## Features

- Predicts the probability of default from 10 applicant and loan details
- Labels each application **High Risk** or **Low Risk**
- Shows the top 5 reasons for every prediction, using SHAP values
- Rejects impossible inputs, such as an age of 5
- Includes a full notebook, from data cleaning to the saved model

## Results

Measured on 6,305 loans the model did not see during training:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression (baseline) | 0.56 | 0.79 | 0.65 |
| Calibrated XGBoost, threshold 0.53 | **0.93** | 0.76 | **0.84** |

When the model says "High Risk", it is right 93% of the time. It still misses about 1 in 4 real defaulters.

## How it works

1. **Clean the data:** remove duplicates and impossible values from about 32,500 loan records.
2. **Train:** compare Logistic Regression with a tuned XGBoost model.
3. **Calibrate:** adjust the probabilities so that they better match real default rates.
4. **Choose the threshold:** pick the cut-off with the best F1 score, using cross-validation on the training data only.
5. **Explain:** use SHAP to show which details raised or lowered the risk.
6. **Serve:** a FastAPI backend and a simple web page.

## Tech stack

Python 3.12, pandas, scikit-learn, XGBoost, SHAP, FastAPI, HTML, CSS and JavaScript

## Run it locally

You need [uv](https://docs.astral.sh/uv/). On a Mac, XGBoost also needs `brew install libomp`.

```bash
git clone https://github.com/NxAmeen/credit-risk-shap.git
cd credit-risk-shap
uv venv --python 3.12
uv pip install -r requirements.txt
uv run uvicorn main:app --reload
```

Then open http://127.0.0.1:8000.

To open the notebook:

```bash
uv pip install notebook shap matplotlib seaborn
uv run jupyter notebook Credit_Risk.ipynb
```

## Project structure

| File | Purpose |
|---|---|
| `Credit_Risk.ipynb` | Data cleaning, training, evaluation and SHAP plots |
| `main.py` | The API that makes and explains predictions |
| `static/` | The web page |
| `credit_risk_model.pkl` | The trained model |
| `best_threshold.pkl` | The chosen decision threshold |
| `credit_risk_dataset.csv` | The loan data |

## Limitations

- SHAP explains how the model reached its prediction, not what causes a person to default.
- This is a learning project, not a tool for real lending decisions.

## Reference

This project builds on [Credit-Risk-Assesment-using-SHAP](https://github.com/tanishq-latent/Credit-Risk-Assesment-using-SHAP) by tanishq-latent. This version adds:

- a corrected F1 calculation and a new decision threshold
- a retrained model
- SHAP reasons for each prediction in the app
- input checks in the API
