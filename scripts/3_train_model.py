#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
3B_full_train_model.py
======================
Pipeline:
  1. (默认) 分类：金属 / 非金属 → 回归：非金属 band_gap
  2. (--skip-classify) 直接全数据回归
  3. 自动保存：
     - metrics.json / regression_metrics.json
     - confusion_matrix.png / roc_curve.png
     - feature_importances.csv / shap_values.csv
     - 模型文件（joblib）
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, KFold, RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, roc_curve
)
import shap

try:
    import xgboost as xgb
    has_xgb = True
except ImportError:
    has_xgb = False
    print("[WARN] xgboost not installed, skipping XGBoost.")

# ==== Utility paths ====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def make_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

# ==== Helper functions ====
def make_is_metal_label(df, threshold=0.1):
    """Generate is_metal label from band_gap"""
    return (df["band_gap"] < threshold).astype(int)

def plot_confusion_matrix(cm, classes, fname):
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

def plot_roc_curve(y_true, y_score, fname):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0,1], [0,1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

def plot_parity(y_true, y_pred, fname):
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    plt.xlabel("True Band Gap (eV)")
    plt.ylabel("Predicted Band Gap (eV)")
    plt.title("Parity Plot")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

# ==== Training functions ====
def train_classification(X, y, figs_dir, eda_dir, cv_splits=5, random_state=42):
    print("[CLASSIFICATION] Training metal/non-metal classifier ...")
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    accuracies, aucs = [], []
    all_true, all_pred, all_probs = [], [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = RandomForestClassifier(n_estimators=300, random_state=random_state)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:,1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        accuracies.append(acc)
        aucs.append(auc)

        all_true.extend(y_test)
        all_pred.extend(y_pred)
        all_probs.extend(y_prob)

        print(f"  Fold {fold}: Accuracy={acc:.3f}, AUC={auc:.3f}")

    print(f"[CLASSIFICATION] Mean Accuracy: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")
    print(f"[CLASSIFICATION] Mean ROC-AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

    # Save confusion matrix & ROC
    cm = confusion_matrix(all_true, all_pred)
    plot_confusion_matrix(cm, ["Non-metal(0)", "Metal(1)"], os.path.join(figs_dir, "confusion_matrix.png"))
    plot_roc_curve(all_true, all_probs, os.path.join(figs_dir, "roc_curve.png"))

    # Save misclassified samples
    df_errors = X.iloc[np.array(all_true) != np.array(all_pred)].copy()
    df_errors["true_label"] = np.array(all_true)[np.array(all_true) != np.array(all_pred)]
    df_errors["pred_label"] = np.array(all_pred)[np.array(all_true) != np.array(all_pred)]
    df_errors.to_csv(os.path.join(eda_dir, "misclassified_samples.csv"))

    return RandomForestClassifier(n_estimators=300, random_state=random_state).fit(X, y)

def train_regression_models(X, y, figs_dir, eda_dir, results_dir, cv_splits=5, random_state=42):
    print("[REGRESSION] Training models ...")
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    search_spaces = {
        "RandomForest": {
            "model": RandomForestRegressor(random_state=random_state),
            "params": {
                "n_estimators": [200, 300, 500],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 2, 4]
            }
        },
        # "SVR": {  # 解开注释可启用
        #     "model": SVR(),
        #     "params": {
        #         "C": [0.1, 1, 10],
        #         "gamma": ["scale", "auto"],
        #         "kernel": ["rbf", "linear"]
        #     }
        # }
    }
    if has_xgb:
        search_spaces["XGBoost"] = {
            "model": xgb.XGBRegressor(random_state=random_state, objective="reg:squarederror"),
            "params": {
                "n_estimators": [200, 300],
                "max_depth": [4, 6, 8],
                "learning_rate": [0.01, 0.05, 0.1]
            }
        }

    models, results = {}, {}
    for name, space in search_spaces.items():
        print(f"[REGRESSION] {name} ...")
        pipe = Pipeline([("scaler", StandardScaler()), ("model", space["model"])])
        rand_search = RandomizedSearchCV(
            pipe, param_distributions={f"model__{k}": v for k, v in space["params"].items()},
            n_iter=10, cv=kf, scoring="neg_mean_absolute_error", random_state=random_state, n_jobs=-1
        )
        rand_search.fit(X, y)
        best_model = rand_search.best_estimator_
        models[name] = best_model

        y_pred = best_model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        rmse = mean_squared_error(y, y_pred) ** 0.5
        r2 = r2_score(y, y_pred)
        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "best_params": rand_search.best_params_}

        # Save feature importances
        if hasattr(best_model.named_steps["model"], "feature_importances_"):
            importances = pd.Series(best_model.named_steps["model"].feature_importances_, index=X.columns).sort_values(ascending=False)
            importances.to_csv(os.path.join(eda_dir, f"{name}_feature_importances.csv"))
            plt.figure(figsize=(6,4))
            importances.head(15).plot(kind="barh")
            plt.title(f"{name} Top 15 Feature Importances")
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(figs_dir, f"{name}_feature_importances.png"), dpi=300)
            plt.close()

        # Save SHAP for tree models
        if name in ["RandomForest", "XGBoost"]:
            explainer = shap.TreeExplainer(best_model.named_steps["model"])
            shap_values = explainer.shap_values(X)
            pd.DataFrame(shap_values, columns=X.columns).to_csv(os.path.join(eda_dir, f"{name}_shap_values.csv"), index=False)
            shap.summary_plot(shap_values, X, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(figs_dir, f"{name}_shap_summary.png"), dpi=300)
            plt.close()

    with open(os.path.join(results_dir, "regression_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    return models

# ==== Main ====
def main(input_file, output_dir, skip_classify=False):
    results_dir = os.path.join(output_dir, "results")
    figs_dir = os.path.join(results_dir, "figs")
    eda_dir = os.path.join(output_dir, "eda")
    make_dirs(results_dir, figs_dir, eda_dir)

    print(f"[MAIN] Loading data from {input_file} ...")
    df = pd.read_csv(input_file)

    features = df.select_dtypes(include=["number"]).drop(columns=["band_gap"], errors="ignore")
    y = df["band_gap"]

    import joblib
    models_dir = os.path.join(results_dir, "models")
    make_dirs(models_dir)

    if skip_classify:
        print("[MODE] Skipping classification, training regression on full dataset.")
        models = train_regression_models(features, y, figs_dir, eda_dir, results_dir)
        for name, model in models.items():
            joblib.dump(model, os.path.join(models_dir, f"regressor_{name}.joblib"))
    else:
        df["is_metal"] = make_is_metal_label(df)
        y_class = df["is_metal"]
        X_class = features.drop(columns=["is_metal"], errors="ignore")

        clf = train_classification(X_class, y_class, figs_dir, eda_dir)
        joblib.dump(clf, os.path.join(models_dir, "classifier_rf.joblib"))

        nonmetal_mask = clf.predict(X_class) == 0
        X_reg = X_class[nonmetal_mask]
        y_reg = y[nonmetal_mask]
        print(f"[MAIN] {nonmetal_mask.sum()} non-metal samples out of {len(y_class)} total.")

        models = train_regression_models(X_reg, y_reg, figs_dir, eda_dir, results_dir)
        for name, model in models.items():
            joblib.dump(model, os.path.join(models_dir, f"regressor_{name}.joblib"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Metal/Non-metal classification + regression pipeline")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_DIR, "features.csv"),
                        help="Input CSV file")
    parser.add_argument("--output-dir", type=str, default=BASE_DIR, help="Base output directory")
    parser.add_argument("--skip-classify", action="store_true", help="Skip classification, train regression on full dataset")
    args = parser.parse_args()
    main(args.input, args.output_dir, skip_classify=args.skip_classify)
