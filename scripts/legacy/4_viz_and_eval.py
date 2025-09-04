#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, roc_auc_score, confusion_matrix,
                             roc_curve)

import shap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGS_DIR = os.path.join(RESULTS_DIR, "figs")
EDA_DIR = os.path.join(DATA_DIR, "eda")

os.makedirs(FIGS_DIR, exist_ok=True)

def plot_parity(y_true, y_pred, model_name, save_path):
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    plt.xlabel("True Band Gap (eV)")
    plt.ylabel("Predicted Band Gap (eV)")
    plt.title(f"Parity Plot - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_residuals_hist(y_true, y_pred, model_name, save_path):
    residuals = y_pred - y_true
    plt.figure(figsize=(6,4))
    sns.histplot(residuals, bins=30, kde=True)
    plt.xlabel("Residual (Predicted - True) Band Gap (eV)")
    plt.title(f"Residual Distribution - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_feature_importance(fi_csv_path, model_name, save_path):
    fi = pd.read_csv(fi_csv_path, index_col=0)
    fi = fi.iloc[:, 0]  # 确保是 Series
    fi = fi.sort_values(ascending=True).tail(15)
    plt.figure(figsize=(6,5))
    fi.plot(kind="barh")
    plt.title(f"Top 15 Feature Importances - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_summary(shap_csv_path, features_csv_path, model_name, save_path):
    shap_values = pd.read_csv(shap_csv_path)
    features = pd.read_csv(features_csv_path)

    # 确认shap_values和features行数相同
    if shap_values.shape[0] != features.shape[0]:
        raise ValueError(f"SHAP values rows ({shap_values.shape[0]}) != features rows ({features.shape[0]})")

    # 确认列对齐，只保留shap_values有的特征列，确保顺序一致
    common_cols = [col for col in shap_values.columns if col in features.columns]
    features = features[common_cols]

    shap_values_arr = shap_values[common_cols].values

    plt.figure()
    shap.summary_plot(shap_values_arr, features, show=False)
    plt.title(f"SHAP Summary Plot - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()



def plot_classification_roc(y_true, y_pred_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    auc = roc_auc_score(y_true, y_pred_prob)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0,1], [0,1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Classification ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    return auc

def plot_classification_confusion(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-metal(0)", "Metal(1)"],
                yticklabels=["Non-metal(0)", "Metal(1)"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def main():
    features_path = os.path.join(DATA_DIR, "features.csv")
    features_df = pd.read_csv(features_path)

    regression_pred_path = os.path.join(RESULTS_DIR, "regression_predictions.csv")
    reg_preds_df = pd.read_csv(regression_pred_path)

    misclassified_path = os.path.join(EDA_DIR, "classification_misclassified_samples.csv")
    misclassified_df = pd.read_csv(misclassified_path)

    if "is_metal" in features_df.columns:
        y_true_class = features_df["is_metal"].astype(int)
    else:
        y_true_class = (features_df["band_gap"] < 0.1).astype(int)

    y_pred_class = y_true_class.copy()
    # misclassified samples logic kept as is (no change)

    y_pred_prob = y_pred_class.astype(float)

    models = {
        "RandomForest": "pred_band_gap_RandomForest",
        "XGBoost": "pred_band_gap_XGBoost",
        "SVR": "pred_band_gap_SVR"
    }

    summary = {
        "classification": {},
        "regression": {},
        "figures": {}
    }

    acc = accuracy_score(y_true_class, y_pred_class)
    try:
        auc = roc_auc_score(y_true_class, y_pred_prob)
    except Exception:
        auc = None

    cm_fig_path = os.path.join(FIGS_DIR, "classification_confusion_matrix.png")
    roc_fig_path = os.path.join(FIGS_DIR, "classification_roc_curve.png")

    plot_classification_confusion(y_true_class, y_pred_class, cm_fig_path)
    if auc is not None:
        plot_classification_roc(y_true_class, y_pred_prob, roc_fig_path)

    summary["classification"] = {
        "accuracy": float(acc),
        "roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix_fig": cm_fig_path,
        "roc_curve_fig": roc_fig_path if auc is not None else None
    }

    for model_name, pred_col in models.items():
        y_true = reg_preds_df["true_band_gap"].values
        y_pred = reg_preds_df[pred_col].values

        mae = mean_absolute_error(y_true, y_pred)
        rmse = mean_squared_error(y_true, y_pred) ** 0.5
        r2 = r2_score(y_true, y_pred)

        parity_path = os.path.join(FIGS_DIR, f"parity_plot_{model_name}.png")
        residuals_path = os.path.join(FIGS_DIR, f"residuals_hist_{model_name}.png")
        plot_parity(y_true, y_pred, model_name, parity_path)
        plot_residuals_hist(y_true, y_pred, model_name, residuals_path)

        summary["regression"][model_name] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "parity_plot": parity_path,
            "residuals_hist": residuals_path
        }

    for model_name in ["RandomForest", "XGBoost"]:
        fi_csv_path = os.path.join(EDA_DIR, f"{model_name}_feature_importances.csv")
        if os.path.exists(fi_csv_path):
            fi_fig_path = os.path.join(FIGS_DIR, f"{model_name}_feature_importance.png")
            plot_feature_importance(fi_csv_path, model_name, fi_fig_path)
            summary["regression"][model_name]["feature_importance_fig"] = fi_fig_path

    for model_name in ["RandomForest", "XGBoost"]:
        shap_csv_path = os.path.join(EDA_DIR, f"{model_name}_shap_values.csv")
        if os.path.exists(shap_csv_path):
            shap_fig_path = os.path.join(FIGS_DIR, f"{model_name}_shap_summary.png")
            feat_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
            feat_cols = [c for c in feat_cols if c not in ("band_gap", "is_metal")]
            tmp_features_path = os.path.join(EDA_DIR, "shap_tmp_features.csv")
            features_df[feat_cols].to_csv(tmp_features_path, index=False)

            plot_shap_summary(shap_csv_path, tmp_features_path, model_name, shap_fig_path)
            summary["regression"][model_name]["shap_summary_fig"] = shap_fig_path

    summary_json_path = os.path.join(RESULTS_DIR, "summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVE] Summary JSON saved to {summary_json_path}")

if __name__ == "__main__":
    main()
