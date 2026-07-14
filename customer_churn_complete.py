"""
Customer Churn Prediction & Customer Segmentation
==================================================

Trains and compares several classifiers on the IBM/Telco Customer Churn
dataset, picks the best one, tunes its decision threshold WITHOUT touching
the test set, segments customers with K-Means on their predicted churn risk,
and writes out plots + a saved model.

Usage
-----
    python customer_churn_complete.py --data Telco_customer_churn.xlsx
    python customer_churn_complete.py --data data.xlsx --no-tune          # fast run, skip RandomizedSearchCV
    python customer_churn_complete.py --data data.xlsx --use-smote        # oversample minority class
    python customer_churn_complete.py --data data.xlsx --show             # also pop up plot windows

Run `python customer_churn_complete.py -h` for all options.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

# Use a non-interactive backend unless the caller explicitly asks to view
# plots (--show). Without this, plt.show() blocks/hangs on any machine
# without a display (CI, servers, containers).
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier,
                               RandomForestClassifier, VotingClassifier)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                              classification_report, confusion_matrix,
                              f1_score, precision_recall_curve,
                              precision_score, recall_score, roc_auc_score,
                              roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                      cross_val_predict, cross_val_score,
                                      train_test_split)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    import joblib
except ImportError:
    joblib = None

try:
    import shap
except ImportError:
    shap = None


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Customer churn prediction & segmentation pipeline")
    p.add_argument("--data", default="Telco_customer_churn.xlsx",
                    help="Path to the Telco churn Excel file (default: %(default)s)")
    p.add_argument("--output-dir", default=".",
                    help="Where to write plots, model, and result tables (default: current dir)")
    p.add_argument("--no-tune", action="store_true",
                    help="Skip RandomizedSearchCV hyperparameter tuning (much faster, slightly worse models)")
    p.add_argument("--use-smote", action="store_true",
                    help="Oversample the minority (churned) class with SMOTE before training")
    p.add_argument("--n-iter", type=int, default=None,
                    help="Override RandomizedSearchCV iterations for both RF and XGB search")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--show", action="store_true",
                    help="Also display plots interactively (requires a display)")
    return p.parse_args()


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        sys.exit(
            f"\nERROR: dataset not found at '{data_path}'.\n"
            "Download the IBM Telco Customer Churn dataset (Telco_customer_churn.xlsx) "
            "and either place it next to this script or pass its path with --data.\n"
        )
    try:
        df = pd.read_excel(data_path)
    except Exception as exc:  # pragma: no cover - user-facing message
        sys.exit(f"\nERROR: could not read '{data_path}' as an Excel file: {exc}\n")

    required_cols = {"Churn Label", "Tenure Months", "Monthly Charges", "Total Charges"}
    missing = required_cols - set(df.columns)
    if missing:
        sys.exit(
            f"\nERROR: dataset is missing expected column(s): {sorted(missing)}. "
            "Is this the IBM Telco Customer Churn dataset?\n"
        )
    return df


# --------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, out: Path, show: bool):
    print("=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape}")
    df.info()
    print("\nChurn Distribution:")
    print(df["Churn Label"].value_counts())
    print(df["Churn Label"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("EDA - Key Distributions", fontsize=16, fontweight="bold")

    sns.histplot(df["Tenure Months"], bins=30, kde=True, ax=axes[0, 0])
    axes[0, 0].set_title("Distribution of Tenure Months")
    axes[0, 0].set_xlabel("Tenure Months")
    axes[0, 0].set_ylabel("Customer Count")

    sns.boxplot(x="Churn Label", y="Tenure Months", data=df, ax=axes[0, 1])
    axes[0, 1].set_title("Churn vs Tenure Months")

    sns.histplot(df["Monthly Charges"], bins=30, kde=True, ax=axes[1, 0], color="orange")
    axes[1, 0].set_title("Distribution of Monthly Charges")
    axes[1, 0].set_xlabel("Monthly Charges")

    sns.boxplot(x="Churn Label", y="Monthly Charges", data=df, ax=axes[1, 1])
    axes[1, 1].set_title("Churn vs Monthly Charges")

    plt.tight_layout()
    plt.savefig(out / "eda_distributions.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("Categorical Features vs Churn", fontsize=16, fontweight="bold")

    sns.countplot(x="Contract", hue="Churn Label", data=df, ax=axes[0, 0])
    axes[0, 0].set_title("Contract vs Churn")

    sns.countplot(x="Internet Service", hue="Churn Label", data=df, ax=axes[0, 1])
    axes[0, 1].set_title("Internet Service vs Churn")

    sns.countplot(x="Payment Method", hue="Churn Label", data=df, ax=axes[1, 0])
    axes[1, 0].set_title("Payment Method vs Churn")
    axes[1, 0].tick_params(axis="x", rotation=15)

    sns.countplot(x="Tech Support", hue="Churn Label", data=df, ax=axes[1, 1])
    axes[1, 1].set_title("Tech Support vs Churn")

    plt.tight_layout()
    plt.savefig(out / "categorical_analysis.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    avg_tenure = df.groupby("Churn Label")["Tenure Months"].mean()
    print(f"\nAverage Tenure by Churn:\n{avg_tenure}")

    contract_churn = pd.crosstab(df["Contract"], df["Churn Label"], normalize="index").mul(100).round(2)
    print(f"\nChurn Rate by Contract (%):\n{contract_churn}")

    numerical_cols = ["Tenure Months", "Monthly Charges", "Churn Value", "Churn Score", "CLTV"]
    correlation_matrix = df[numerical_cols].corr()

    fig = plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix", fontweight="bold")
    plt.savefig(out / "correlation_matrix.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------
# Cleaning & feature engineering
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 70)
    print("DATA CLEANING")
    print("=" * 70)

    df = df.copy()
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    print(f"Null values in Total Charges: {df['Total Charges'].isnull().sum()}")
    df["Total Charges"] = df["Total Charges"].fillna(df["Monthly Charges"] * df["Tenure Months"])
    df["Total Charges"] = df["Total Charges"].fillna(0)

    drop_columns = ["CustomerID", "Count", "Country", "State", "Zip Code",
                     "Lat Long", "Latitude", "Longitude", "Churn Label",
                     "Churn Score", "CLTV", "Churn Reason", "City"]
    drop_columns = [c for c in drop_columns if c in df.columns]
    df = df.drop(columns=drop_columns)
    print(f"Shape after dropping columns: {df.shape}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 70)
    print("FEATURE ENGINEERING")
    print("=" * 70)

    df = df.copy()
    df["Avg Monthly Spend"] = df["Total Charges"] / df["Tenure Months"].replace(0, 1)

    def tenure_group(months):
        if months <= 12:
            return "0-1yr"
        elif months <= 24:
            return "1-2yr"
        elif months <= 48:
            return "2-4yr"
        return "4yr+"

    df["Tenure Group"] = df["Tenure Months"].apply(tenure_group)

    service_cols = ["Phone Service", "Multiple Lines", "Internet Service",
                     "Online Security", "Online Backup", "Device Protection",
                     "Tech Support", "Streaming TV", "Streaming Movies"]
    service_cols = [c for c in service_cols if c in df.columns]

    df["Total Services"] = (df[service_cols] == "Yes").sum(axis=1)
    df["Has Multiple Services"] = (df["Total Services"] >= 3).astype(int)
    df["Charges per Service"] = df["Monthly Charges"] / df["Total Services"].replace(0, 1)

    if "Senior Citizen" in df.columns:
        df["Senior_NoSupport"] = ((df["Senior Citizen"] == "Yes") &
                                   (df.get("Tech Support", "No") == "No")).astype(int)

    if "Contract" in df.columns:
        df["ShortContract_HighCharge"] = ((df["Contract"] == "Month-to-month") &
                                           (df["Monthly Charges"] > df["Monthly Charges"].median())).astype(int)

    if "Paperless Billing" in df.columns and "Contract" in df.columns:
        df["Paperless_Monthly"] = ((df["Paperless Billing"] == "Yes") &
                                    (df["Contract"] == "Month-to-month")).astype(int)

    if "Payment Method" in df.columns:
        df["ElectronicCheck_Risk"] = (df["Payment Method"] == "Electronic check").astype(int)

    df["Tenure_x_Contract_Risk"] = df["Tenure Months"] * df.get("ShortContract_HighCharge", 0)
    df["Low_Tenure_Flag"] = (df["Tenure Months"] <= 6).astype(int)

    print(f"Shape after feature engineering: {df.shape}")
    return df


# --------------------------------------------------------------------------
# Modeling
# --------------------------------------------------------------------------
def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred)
    rec = recall_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred)
    auc = roc_auc_score(y_te, y_prob) if y_prob is not None else None

    print(f"\nMODEL: {name}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    if auc is not None:
        print(f"ROC-AUC  : {auc:.4f}")
    print(classification_report(y_te, y_pred))

    return {"Model": name, "Accuracy": acc, "Precision": prec,
            "Recall": rec, "F1": f1, "AUC": auc, "Model_Object": model}


def tune_random_forest(X_train_res, y_train_res, random_state, n_iter):
    print("=" * 70)
    print("HYPERPARAMETER TUNING — RANDOM FOREST")
    print("=" * 70)
    rf_param_dist = {
        "n_estimators": [200, 300, 400, 500, 600],
        "max_depth": [4, 6, 8, 10, 12, 15, None],
        "min_samples_split": [2, 5, 10, 15],
        "min_samples_leaf": [1, 2, 4, 6],
        "max_features": ["sqrt", "log2", 0.5],
        "class_weight": [None, "balanced", "balanced_subsample"],
    }
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=random_state),
        param_distributions=rf_param_dist,
        n_iter=n_iter or 40, scoring="accuracy", cv=5, random_state=random_state, n_jobs=-1,
    )
    rf_search.fit(X_train_res, y_train_res)
    print(f"Best RF params: {rf_search.best_params_}")
    return rf_search.best_estimator_


def tune_xgboost(X_train_res, y_train_res, neg, pos, random_state, n_iter):
    print("=" * 70)
    print("HYPERPARAMETER TUNING — XGBOOST")
    print("=" * 70)
    xgb_param_dist = {
        "n_estimators": [200, 300, 400, 500, 600],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "reg_alpha": [0, 0.01, 0.1, 1],
        "reg_lambda": [0.5, 1, 1.5, 2],
        "scale_pos_weight": [1, neg / pos],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=random_state),
        param_distributions=xgb_param_dist,
        n_iter=n_iter or 50, scoring="accuracy", cv=5, random_state=random_state, n_jobs=-1,
    )
    xgb_search.fit(X_train_res, y_train_res)
    print(f"Best XGB params: {xgb_search.best_params_}")
    return xgb_search.best_estimator_


def select_threshold_via_cv(model, X_train_res, y_train_res, random_state):
    """
    Pick the accuracy-maximizing decision threshold using ONLY the training
    set (via 5-fold out-of-fold predictions), never the test set. This
    avoids leaking test-set information into model selection.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_prob = cross_val_predict(model, X_train_res, y_train_res, cv=cv, method="predict_proba")[:, 1]

    thresholds = np.arange(0.30, 0.71, 0.01)
    best_t, best_acc = 0.5, accuracy_score(y_train_res, (oof_prob >= 0.5).astype(int))
    for t in thresholds:
        acc = accuracy_score(y_train_res, (oof_prob >= t).astype(int))
        if acc > best_acc:
            best_t, best_acc = t, acc
    return round(float(best_t), 2), best_acc


# --------------------------------------------------------------------------
# Extra evaluation visuals: PR curve, calibration curve, lift/gains, SHAP
# --------------------------------------------------------------------------
def plot_precision_recall_curve(y_test, y_prob, model_name, out: Path, show: bool):
    """PR curve is more informative than ROC on an imbalanced target like churn."""
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    baseline = y_test.mean()

    fig = plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, label=f"{model_name} (AP={ap:.3f})")
    plt.axhline(y=baseline, color="gray", linestyle="--", linewidth=1,
                label=f"Baseline (churn rate={baseline:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve", fontweight="bold")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "precision_recall_curve.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return ap


def plot_calibration_curve(y_test, y_prob, model_name, out: Path, show: bool):
    """
    Checks whether predicted probabilities are trustworthy (a predicted 0.7
    should mean ~70% of such customers actually churn). This matters here
    because customer segmentation is built directly on these probabilities.
    """
    frac_pos, mean_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="quantile")

    fig = plt.figure(figsize=(7, 6))
    plt.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=model_name)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfectly calibrated")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Churn Rate")
    plt.title("Calibration Curve", fontweight="bold")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "calibration_curve.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_lift_gains_chart(y_test, y_prob, model_name, out: Path, show: bool):
    """
    Business-facing view: if you rank customers by predicted risk and
    contact the top X%, what fraction of actual churners have you reached,
    and how much better is that than contacting X% at random?
    """
    order = np.argsort(-y_prob)
    y_sorted = np.asarray(y_test)[order]
    n = len(y_sorted)
    total_positives = y_sorted.sum()

    cum_positives = np.cumsum(y_sorted)
    pct_targeted = np.arange(1, n + 1) / n
    pct_captured = cum_positives / total_positives
    lift = pct_captured / pct_targeted

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(pct_targeted * 100, pct_captured * 100, linewidth=2, color="steelblue", label=model_name)
    axes[0].plot([0, 100], [0, 100], "k--", linewidth=1, label="Random targeting")
    axes[0].set_xlabel("% of Customers Targeted (by predicted risk)")
    axes[0].set_ylabel("% of Actual Churners Captured")
    axes[0].set_title("Cumulative Gains Chart", fontweight="bold")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(pct_targeted * 100, lift, linewidth=2, color="darkorange")
    axes[1].axhline(y=1, color="k", linestyle="--", linewidth=1, label="No lift (random)")
    axes[1].set_xlabel("% of Customers Targeted (by predicted risk)")
    axes[1].set_ylabel("Lift")
    axes[1].set_title("Lift Chart", fontweight="bold")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out / "lift_gains_chart.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    top10_lift = lift[int(n * 0.10) - 1]
    top20_lift = lift[int(n * 0.20) - 1]
    print(f"Lift at top 10% targeted: {top10_lift:.2f}x  |  Lift at top 20% targeted: {top20_lift:.2f}x")
    return {"lift_at_10pct": float(top10_lift), "lift_at_20pct": float(top20_lift)}


def plot_shap_summary(model, X_background, X_explain, feature_names, out: Path, show: bool, sample_size: int = 150):
    """
    SHAP summary plot: shows not just which features matter (like the
    feature-importance bar chart already does) but which DIRECTION each
    feature pushes churn risk, per customer. Skipped gracefully if the
    `shap` package isn't installed or the explainer fails for this model.
    """
    if shap is None:
        print("\n`shap` not installed — skipping SHAP plots. `pip install shap` to enable this.")
        return

    print("\nComputing SHAP values (this can take a minute for non-tree models)...")
    try:
        rng = np.random.RandomState(0)
        bg_idx = rng.choice(X_background.shape[0], size=min(50, X_background.shape[0]), replace=False)
        ex_idx = rng.choice(X_explain.shape[0], size=min(sample_size, X_explain.shape[0]), replace=False)
        background = X_background[bg_idx]
        sample = X_explain[ex_idx]

        if hasattr(model, "feature_importances_"):
            # Fast, exact path for tree-based models (RF, GB, XGBoost)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(sample)
            if isinstance(shap_values, list):  # some sklearn tree models return [class0, class1]
                shap_values = shap_values[1]
        else:
            # Generic, model-agnostic path (e.g. Logistic Regression, Voting Ensemble)
            explainer = shap.Explainer(model.predict_proba, background, feature_names=feature_names)
            sv = explainer(sample, max_evals=2 * X_background.shape[1] + 1)
            shap_values = sv[..., 1].values if sv.values.ndim == 3 else sv.values

        fig = plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, sample, feature_names=feature_names, show=False, max_display=20)
        plt.title("SHAP Summary — Feature Impact on Churn Risk", fontweight="bold")
        plt.tight_layout()
        plt.savefig(out / "shap_summary.png", dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        print(f"Saved SHAP summary plot to {out / 'shap_summary.png'}")
    except Exception as exc:
        print(f"SHAP explanation failed for this model ({exc}); skipping shap_summary.png.")


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------
def segment_customers(X, churn_prob, out: Path, show: bool, random_state):
    print("=" * 70)
    print("CUSTOMER SEGMENTATION")
    print("=" * 70)

    segmentation_data = pd.DataFrame({
        "Tenure Months": X["Tenure Months"].values,
        "Monthly Charges": X["Monthly Charges"].values,
        "Total Charges": X["Total Charges"].values,
        "Churn Probability": churn_prob,
    })
    seg_scaler = StandardScaler()
    scaled_seg = seg_scaler.fit_transform(segmentation_data)

    wcss = []
    for k in range(1, 16):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(scaled_seg)
        wcss.append(km.inertia_)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(range(1, 16), wcss, marker="o", color="steelblue", linewidth=2, markersize=8)
    plt.axvline(x=3, color="red", linestyle="--", alpha=0.7, label="Optimal k=3")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("WCSS")
    plt.title("Elbow Method for Optimal k", fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out / "elbow_method.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    kmeans = KMeans(n_clusters=3, random_state=random_state, n_init=10)
    segmentation_data["Cluster"] = kmeans.fit_predict(scaled_seg)
    cluster_summary = segmentation_data.groupby("Cluster").mean().round(2)
    cluster_order = cluster_summary["Churn Probability"].sort_values()

    cluster_names = {
        cluster_order.index[0]: "Loyal Customers",
        cluster_order.index[1]: "At-Risk Customers",
        cluster_order.index[2]: "High Risk Customers",
    }
    segmentation_data["Segment"] = segmentation_data["Cluster"].map(cluster_names)
    print("\nCluster Summary (Means):")
    print(cluster_summary)
    print("\nCustomer Segment Counts:")
    print(segmentation_data["Segment"].value_counts())

    palette = {"Loyal Customers": "#2ecc71", "At-Risk Customers": "#f39c12", "High Risk Customers": "#e74c3c"}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Customer Segmentation", fontsize=16, fontweight="bold")
    for ax, (xcol, ycol) in zip(axes, [
            ("Monthly Charges", "Churn Probability"),
            ("Tenure Months", "Churn Probability"),
            ("Total Charges", "Churn Probability")]):
        sns.scatterplot(x=xcol, y=ycol, hue="Segment", data=segmentation_data, palette=palette, alpha=0.6, ax=ax)
        ax.set_title(f"{xcol} vs Churn Probability")
        ax.get_legend().remove()

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout()
    plt.savefig(out / "customer_segments.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return segmentation_data


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    run_eda(df, out, args.show)

    df = clean_data(df)
    df = engineer_features(df)

    print("=" * 70)
    print("ENCODING")
    print("=" * 70)
    df_encoded = pd.get_dummies(df, drop_first=True)
    print(f"Shape after encoding: {df_encoded.shape}")

    X = df_encoded.drop("Churn Value", axis=1)
    y = df_encoded["Churn Value"]
    print(f"\nClass distribution:\n{y.value_counts()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.random_state, stratify=y
    )
    print(f"\nTrain size: {X_train.shape} | Test size: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_scaled_full = scaler.transform(X)

    if args.use_smote:
        from imblearn.over_sampling import SMOTE
        print("\nApplying SMOTE to the training set only...")
        X_train_res, y_train_res = SMOTE(random_state=args.random_state).fit_resample(X_train_scaled, y_train)
    else:
        X_train_res, y_train_res = X_train_scaled, y_train

    print("\nTraining class distribution:")
    print(pd.Series(y_train_res).value_counts())

    neg, pos = np.bincount(y_train_res)

    if args.no_tune:
        print("\n--no-tune set: using fixed, reasonable hyperparameters instead of RandomizedSearchCV.")
        rf_tuned = RandomForestClassifier(n_estimators=300, max_depth=10,
                                           class_weight="balanced", random_state=args.random_state)
        rf_tuned.fit(X_train_res, y_train_res)
        xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                             eval_metric="logloss", random_state=args.random_state)
        xgb.fit(X_train_res, y_train_res)
    else:
        rf_tuned = tune_random_forest(X_train_res, y_train_res, args.random_state, args.n_iter)
        xgb = tune_xgboost(X_train_res, y_train_res, neg, pos, args.random_state, args.n_iter)

    results = []
    lr = LogisticRegression(max_iter=1000, random_state=args.random_state)
    results.append(evaluate_model("Logistic Regression", lr, X_train_res, y_train_res, X_test_scaled, y_test))
    results.append(evaluate_model("Random Forest", rf_tuned, X_train_res, y_train_res, X_test_scaled, y_test))

    gb = GradientBoostingClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                     random_state=args.random_state)
    results.append(evaluate_model("Gradient Boosting", gb, X_train_res, y_train_res, X_test_scaled, y_test))
    results.append(evaluate_model("XGBoost", xgb, X_train_res, y_train_res, X_test_scaled, y_test))

    voting_clf = VotingClassifier(estimators=[("rf", rf_tuned), ("gb", gb), ("lr", lr), ("xgb", xgb)], voting="soft")
    results.append(evaluate_model("Voting Ensemble", voting_clf, X_train_res, y_train_res, X_test_scaled, y_test))

    comparison_df = pd.DataFrame([{k: v for k, v in r.items() if k != "Model_Object"} for r in results])
    comparison_df["AUC"] = comparison_df["AUC"].fillna(0)
    comparison_df = comparison_df.sort_values("Accuracy", ascending=False)

    print("=" * 70)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv(out / "model_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    comparison_df.set_index("Model")[metrics].plot(kind="bar", ax=axes[0], colormap="tab10", edgecolor="black")
    axes[0].set_title("Model Comparison — All Metrics", fontweight="bold")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].legend(loc="lower right")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_xlabel("")

    axes[1].barh(comparison_df["Model"], comparison_df["AUC"], color="steelblue", edgecolor="black")
    axes[1].set_title("Models by ROC-AUC Score", fontweight="bold")
    axes[1].set_xlim(0.5, 1.0)
    axes[1].axvline(x=0.9, color="red", linestyle="--", label="0.90 threshold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out / "model_comparison.png", dpi=150, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    fig = plt.figure(figsize=(10, 8))
    for r in results:
        model = r["Model_Object"]
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = roc_auc_score(y_test, y_prob)
            plt.plot(fpr, tpr, label=f"{r['Model']} (AUC={auc_val:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.savefig(out / "roc_curves.png", dpi=150, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    best_row = comparison_df.iloc[0]
    best_model_name = best_row["Model"]
    best_model_obj = next(r["Model_Object"] for r in results if r["Model"] == best_model_name)

    # --- Threshold tuning: selected on TRAIN data only (via CV), applied to test ---
    print("=" * 70)
    print("THRESHOLD TUNING (cross-validated on training data, evaluated once on test set)")
    print("=" * 70)
    if hasattr(best_model_obj, "predict_proba"):
        best_threshold, cv_train_acc = select_threshold_via_cv(best_model_obj, X_train_res, y_train_res, args.random_state)
        print(f"Threshold chosen from train-set CV: {best_threshold} (train CV accuracy: {cv_train_acc:.4f})")
        y_prob_best = best_model_obj.predict_proba(X_test_scaled)[:, 1]
        best_preds = (y_prob_best >= best_threshold).astype(int)
        test_acc_at_threshold = accuracy_score(y_test, best_preds)
        print(f"Resulting TEST accuracy at this threshold: {test_acc_at_threshold:.4f} "
              f"(vs {best_row['Accuracy']:.4f} at default 0.5)")
    else:
        best_preds = best_model_obj.predict(X_test_scaled)
        best_threshold = 0.5

    print(f"\nBEST MODEL: {best_model_name} (threshold={best_threshold})")

    # --- Extra evaluation visuals ---
    extra_metrics = {}
    if hasattr(best_model_obj, "predict_proba"):
        extra_metrics["average_precision"] = plot_precision_recall_curve(
            y_test, y_prob_best, best_model_name, out, args.show)
        plot_calibration_curve(y_test, y_prob_best, best_model_name, out, args.show)
        extra_metrics.update(plot_lift_gains_chart(y_test, y_prob_best, best_model_name, out, args.show))
        plot_shap_summary(best_model_obj, X_train_res, X_test_scaled, list(X.columns), out, args.show)

    cm = confusion_matrix(y_test, best_preds)
    fig = plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Churned", "Churned"], yticklabels=["Not Churned", "Churned"])
    plt.title(f"Confusion Matrix — {best_model_name}", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    # Feature importance: from the best model if it exposes importances,
    # otherwise fall back to the tuned Random Forest.
    importance_source = best_model_obj if hasattr(best_model_obj, "feature_importances_") else rf_tuned
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importance_source.feature_importances_,
    }).sort_values("Importance", ascending=False)

    print("\nTop 20 Feature Importances:")
    print(feature_importance.head(20).to_string(index=False))
    feature_importance.to_csv(out / "feature_importance.csv", index=False)

    fig = plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance", y="Feature", data=feature_importance.head(20), palette="viridis")
    plt.title("Top 20 Feature Importances", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=150, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    print("=" * 70)
    print("5-FOLD STRATIFIED CROSS-VALIDATION (best model)")
    print("=" * 70)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    for scoring in ["accuracy", "recall", "roc_auc", "f1"]:
        scores = cross_val_score(best_model_obj, X_scaled_full, y, cv=cv, scoring=scoring)
        print(f"{scoring.upper():12s}: {scores.mean():.4f} \u00b1 {scores.std():.4f}  | Scores: {np.round(scores, 4)}")

    # Save model artifacts
    if joblib is not None:
        joblib.dump({"model": best_model_obj, "scaler": scaler, "threshold": best_threshold,
                      "feature_columns": list(X.columns)}, out / "best_model.joblib")
        print(f"\nSaved trained model + scaler to {out / 'best_model.joblib'}")
    else:
        print("\njoblib not installed — skipping model save. `pip install joblib` to enable this.")

    # --- Customer segmentation (uses the best model's own probabilities) ---
    churn_prob_full = best_model_obj.predict_proba(X_scaled_full)[:, 1]
    segmentation_data = segment_customers(X, churn_prob_full, out, args.show, args.random_state)
    segmentation_data.to_csv(out / "customer_segments.csv", index=False)

    print("=" * 70)
    print("BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("=" * 70)
    segment_stats = segmentation_data.groupby("Segment").agg(
        Count=("Churn Probability", "count"),
        Avg_Churn_Prob=("Churn Probability", "mean"),
        Avg_Tenure=("Tenure Months", "mean"),
        Avg_Monthly_Chrg=("Monthly Charges", "mean"),
        Avg_Total_Chrg=("Total Charges", "mean"),
    ).round(2)
    print(segment_stats.to_string())

    recommendations = {
        "High Risk Customers": [
            "Offer onboarding incentives & loyalty programs in first 6 months",
            "Provide personalized tech support during early tenure",
            "Offer contract upgrades with discounted rates to lock in commitment",
        ],
        "At-Risk Customers": [
            "Launch targeted retention campaigns with service upgrades",
            "Identify service pain points through satisfaction surveys",
            "Offer bundled services at discounted rates",
        ],
        "Loyal Customers": [
            "Upsell premium features gradually",
            "Reward loyalty with exclusive discounts and VIP programs",
            "Use as brand ambassadors or for referral programs",
        ],
    }
    for segment, tips in recommendations.items():
        print(f"\n{segment}:")
        for tip in tips:
            print(f"  - {tip}")

    final_accuracy = accuracy_score(y_test, best_preds)
    summary = {
        "dataset_customers": int(df_encoded.shape[0]),
        "features": int(df_encoded.shape[1] - 1),
        "models_trained": len(results),
        "best_model": best_model_name,
        "best_threshold": float(best_threshold),
        "test_accuracy": float(final_accuracy),
        "test_roc_auc": float(best_row["AUC"]),
        "customer_segments": int(segmentation_data["Segment"].nunique()),
        "highest_risk_segment": segmentation_data.groupby("Segment")["Churn Probability"].mean().idxmax(),
        **extra_metrics,
    }

    print("=" * 70)
    print("FINAL PROJECT SUMMARY")
    print("=" * 70)
    for k, v in summary.items():
        print(f"  {k:22s}: {v}")

    with open(out / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved run summary to {out / 'run_summary.json'}")


if __name__ == "__main__":
    main()
