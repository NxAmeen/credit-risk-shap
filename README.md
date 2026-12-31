# Credit Risk Assessment with SHAP

Predicts whether a loan applicant is likely to default, and shows the main reasons behind each prediction.

> Based on [Credit-Risk-Assesment-using-SHAP](https://github.com/tanishq-latent/Credit-Risk-Assesment-using-SHAP) by **tanishq-latent**, who built the original notebook, API and web page. The changes made in this version are listed below.

## Results on the test set (6,305 loans)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression (baseline) | 0.56 | 0.79 | 0.65 |
| Calibrated XGBoost, threshold 0.53 | 0.93 | 0.76 | 0.84 |

## What changed from the original

- Corrected the F1 formula used to choose the decision threshold.
- The threshold is now chosen with cross-validation on the training data, using the same model that is saved.
- SHAP plots in the notebook now explain the tuned model.
- The app shows the top reasons (SHAP values) for every prediction.
- The API rejects impossible inputs and calculates the loan-to-income ratio itself.
- Amounts are shown in dollars, which appears to be the currency of the dataset.
- Moved to Python 3.12, which the pinned XGBoost version needs.

## Run it

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. On a Mac, XGBoost also needs `brew install libomp`.

To re-run the notebook, also install `notebook shap matplotlib seaborn`.

## Limitations

- About 1 in 4 real defaulters are still missed at this threshold.
- SHAP explains what the model did, not what causes someone to default.
- This is a learning project, not a tool for real lending decisions.
