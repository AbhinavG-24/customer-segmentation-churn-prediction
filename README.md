# Customer Churn Prediction & Customer Segmentation

## Project Overview

This project predicts customer churn using machine learning and segments customers into behavior-based groups. The objective is to help telecom companies identify customers who are likely to leave and act on it before they do.

The pipeline covers:

- Exploratory Data Analysis (EDA)
- Data Cleaning & Preprocessing
- Feature Engineering
- Churn Prediction with Multiple ML Models
- Model Comparison & Evaluation
- Customer Segmentation with K-Means Clustering
- Business Insights & Recommendations

---

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset
**Customers:** 7,043
**Raw columns:** 33 (grows to 43 modeling features after feature engineering + one-hot encoding)

The dataset contains customer demographics, subscribed services, billing details, contract information, and churn status.

> **The dataset file is not included in this repository.** Download `Telco_customer_churn.xlsx` (search "IBM Telco Customer Churn dataset") and place it in the project root, or pass its path with `--data`.

---

## Project Workflow

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Feature Engineering & Encoding
5. Train/Test Split
6. Feature Scaling
7. Model Training (5 models)
8. Model Evaluation & Comparison
9. ROC Curve Analysis
10. Decision-Threshold Tuning (cross-validated, not tuned on the test set — see [Methodology Notes](#methodology-notes))
11. Feature Importance
12. 5-Fold Stratified Cross-Validation
13. Customer Segmentation with K-Means
14. Business Insights & Recommendations
15. Model Persistence

---

## Machine Learning Models Used

- Logistic Regression
- Random Forest (tuned via `RandomizedSearchCV`)
- Gradient Boosting
- XGBoost (tuned via `RandomizedSearchCV`)
- Voting Ensemble (soft voting over the four above)

---

## Customer Segmentation

K-Means clustering (k=3, chosen via the elbow method) groups customers by tenure, monthly/total charges, and predicted churn probability into:

- **Loyal Customers** — lowest churn risk
- **At-Risk Customers** — moderate churn risk
- **High Risk Customers** — highest churn risk

Each segment gets a distinct retention strategy (see [Business Insights](#business-insights)).

---

## Technologies Used

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- XGBoost
- imbalanced-learn (optional SMOTE)
- OpenPyXL (reading `.xlsx`)
- joblib (model persistence)
- SHAP (model explainability)
- Streamlit (live demo app)

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Get the dataset (see [Dataset](#dataset)) and place `Telco_customer_churn.xlsx` in the project root.

---

## Usage

Run the full pipeline (includes hyperparameter search — can take several minutes):

```bash
python customer_churn_complete.py --data Telco_customer_churn.xlsx
```

Useful options:

```bash
# Fast run with fixed, reasonable hyperparameters instead of RandomizedSearchCV
python customer_churn_complete.py --data Telco_customer_churn.xlsx --no-tune

# Oversample the minority (churned) class with SMOTE before training
python customer_churn_complete.py --data Telco_customer_churn.xlsx --use-smote

# Write outputs to a specific folder
python customer_churn_complete.py --data Telco_customer_churn.xlsx --output-dir results/

# Also pop up plot windows interactively (requires a display)
python customer_churn_complete.py --data Telco_customer_churn.xlsx --show
```

Run `python customer_churn_complete.py -h` for the full list of flags.

Each run writes:
- All plots (`.png`) listed below
- `model_comparison.csv`, `feature_importance.csv`, `customer_segments.csv`
- `run_summary.json` — headline metrics for the run
- `best_model.joblib` — the trained best model + fitted scaler + chosen threshold + feature column order, ready to load with `joblib.load()` for inference on new data

---

## Live Demo App

Once you've run the pipeline once (so `best_model.joblib` exists), launch the interactive demo:

```bash
streamlit run app.py
```

Fill in a customer's details in the form to get a live churn probability, an approximate risk segment, and (when the best model is tree-based) a per-prediction breakdown of which factors pushed the risk up or down, via SHAP.

---

## Project Results

Results below are from the original reference run on the full 7,043-row dataset. Your numbers will vary slightly by run (RandomizedSearchCV, KMeans, and SMOTE all use randomness) and will differ substantially on the small synthetic/sample data used for testing.

| Metric | Value |
|---|---|
| Dataset Size | 7,043 customers |
| Features (after encoding) | 43 |
| Models Trained | 5 |
| Best Model | Voting Ensemble |
| Accuracy | **81.12%** |
| ROC-AUC | **85.78%** |
| Customer Segments | 3 |

---

## Visualizations

Generated on every run:

- `eda_distributions.png` — tenure & monthly charges distributions
- `categorical_analysis.png` — contract, internet service, payment method, tech support vs. churn
- `correlation_matrix.png` — correlation heatmap of numeric features
- `model_comparison.png` — accuracy/precision/recall/F1/AUC across all 5 models
- `roc_curves.png` — ROC curve per model
- `confusion_matrix.png` — confusion matrix for the best model
- `feature_importance.png` — top 20 most important features
- `precision_recall_curve.png` — precision vs. recall for the best model (more informative than ROC on an imbalanced target)
- `calibration_curve.png` — checks whether predicted probabilities are trustworthy, since segmentation depends on them
- `lift_gains_chart.png` — cumulative gains + lift chart: how many actual churners you catch by targeting the top X% highest-risk customers, vs. random targeting
- `shap_summary.png` — SHAP summary plot: which features push churn risk up or down, and by how much per customer (skipped automatically if `shap` isn't installed, or if the explainer isn't supported for the winning model)
- `elbow_method.png` — WCSS vs. k for choosing cluster count
- `customer_segments.png` — segments plotted against charges/tenure/churn probability

---

## Business Insights

The project identifies:

- Customers with high churn probability
- The strongest drivers of churn (via feature importance)
- Customer segments that need distinct retention strategies

Recommendations by segment:

**High Risk Customers**
- Onboarding incentives & loyalty programs in the first 6 months
- Personalized tech support during early tenure
- Contract upgrades with discounted rates to lock in commitment

**At-Risk Customers**
- Targeted retention campaigns with service upgrades
- Satisfaction surveys to identify pain points
- Bundled services at discounted rates

**Loyal Customers**
- Gradual upsell of premium features
- Loyalty rewards & VIP programs
- Referral / brand ambassador programs

---

## Methodology Notes

A few points worth knowing if you build on this:

- **Threshold tuning does not touch the test set.** The decision threshold is chosen by 5-fold cross-validated out-of-fold predictions on the *training* data only, then applied once to the test set for the final reported accuracy. (An earlier version of this script scanned thresholds directly against test-set accuracy — that leaks test information into the "final" number and overstates performance. This has been fixed.)
- **Segmentation uses the best model's own churn probabilities**, not always Random Forest's, so the segments reflect whichever model actually won the comparison.
- **Feature importance** is read from the best model when it exposes `feature_importances_` (tree-based models); otherwise it falls back to the tuned Random Forest.
- The scaler is fit on the training split only, then applied to test/full data — no leakage there.
- SMOTE is optional (`--use-smote`) and, when used, is applied only to the training fold — never to validation or test data.

---

## Project Structure

```
customer-segmentation-churn-prediction/
│
├── customer_churn_complete.py   # full pipeline (CLI-driven, see Usage)
├── app.py                       # Streamlit live-prediction demo
├── requirements.txt
├── README.md
├── .gitignore
│
├── .github/workflows/ci.yml     # CI: smoke-tests the pipeline on every push/PR
├── tests/
│   └── make_synthetic_data.py   # generates a fake dataset for local/CI smoke tests
│
├── eda_distributions.png
├── categorical_analysis.png
├── correlation_matrix.png
├── model_comparison.png
├── roc_curves.png
├── precision_recall_curve.png
├── calibration_curve.png
├── lift_gains_chart.png
├── shap_summary.png
├── confusion_matrix.png
├── feature_importance.png
├── elbow_method.png
└── customer_segments.png
```

`Telco_customer_churn.xlsx` (input data) and all files generated by running the script (`*.csv`, `*.joblib`, `run_summary.json`) are gitignored — they're either external data or reproducible outputs, not source.

---

## Continuous Integration

`.github/workflows/ci.yml` runs on every push/PR to `main`: it installs dependencies, generates a small synthetic dataset (`tests/make_synthetic_data.py`, since the real dataset isn't distributed in this repo), runs the full pipeline in fast mode (`--no-tune`), and checks that all expected output files are produced. Run the same check locally with:

```bash
python tests/make_synthetic_data.py ci_data.xlsx 400
python customer_churn_complete.py --data ci_data.xlsx --output-dir ci_out --no-tune
```

---

## Future Improvements

- REST API deployment (FastAPI/Flask) using the saved `best_model.joblib`, for programmatic access alongside the Streamlit demo
- LightGBM/CatBoost as additional candidate models
- Unit tests for the feature engineering and threshold-selection logic specifically (CI currently smoke-tests the pipeline end-to-end, not each function in isolation)
- Config file (YAML) instead of/alongside CLI flags for reproducible runs
- Track experiments across runs (e.g. MLflow) instead of a single `run_summary.json` per run

---

## Author

**Mishthi Rastogi**

---

## License

This project is intended for educational and academic purposes. No `LICENSE` file is currently included — if you plan to reuse this code, consider adding an explicit open-source license (e.g. MIT) to make the terms clear to others.
