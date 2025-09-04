#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, KFold, train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_curve)
import shap

try:
    import xgboost as xgb
    has_xgb = True
except ImportError:
    has_xgb = False
    print("[WARN] xgboost not installed, will skip XGBoost models.")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGS_DIR = os.path.join(RESULTS_DIR, "figs")
EDA_DIR = os.path.join(DATA_DIR, "eda")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)

def make_is_metal_label(df, threshold=0.1):
    """根据band_gap给is_metal标签：band_gap < threshold为金属"""
    is_metal = (df["band_gap"] < threshold).astype(int)
    return is_metal

def plot_confusion_matrix(cm, classes, fname, figsize=(5,4)):
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"[SAVE] Confusion matrix saved to {os.path.basename(fname)}")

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
    print(f"[SAVE] ROC curve saved to {os.path.basename(fname)}")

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
    print(f"[SAVE] Parity plot saved to {os.path.basename(fname)}")

def train_classification(X, y, cv_splits=5, random_state=42):
    print("[CLASSIFICATION] Starting classification (Metal vs Non-metal)...")
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    accuracies, aucs = [], []
    all_true, all_pred, all_probs = [], [], []

    fold_idx = 1
    for train_idx, test_idx in skf.split(X, y):
        print(f"[CLASSIFICATION] Fold {fold_idx} ...")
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

        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())
        all_probs.extend(y_prob.tolist())

        print(f"  Fold {fold_idx} Accuracy: {acc:.3f}, AUC: {auc:.3f}")
        fold_idx += 1

    print(f"[CLASSIFICATION] Mean Accuracy: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")
    print(f"[CLASSIFICATION] Mean ROC-AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

    # Confusion matrix & ROC curve on full data
    cm = confusion_matrix(all_true, all_pred)
    plot_confusion_matrix(cm, classes=["Non-metal(0)","Metal(1)"], fname=os.path.join(FIGS_DIR, "confusion_matrix.png"))
    plot_roc_curve(all_true, all_probs, fname=os.path.join(FIGS_DIR, "roc_curve.png"))

    # 输出误判样本列表
    df_errors = X.iloc[np.array(all_true) != np.array(all_pred)].copy()
    df_errors.loc[:, "true_label"] = np.array(all_true)[np.array(all_true) != np.array(all_pred)]
    df_errors.loc[:, "pred_label"] = np.array(all_pred)[np.array(all_true) != np.array(all_pred)]
    df_errors.to_csv(os.path.join(EDA_DIR, "classification_misclassified_samples.csv"))
    print(f"[SAVE] Misclassified samples saved to classification_misclassified_samples.csv")

    return RandomForestClassifier(n_estimators=300, random_state=random_state).fit(X, y)

def train_regression_models(X, y, cv_splits=5, random_state=42):
    print("[REGRESSION] Starting regression on non-metal samples...")

    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    models = {}
    results = {}

    # 准备模型及其搜索空间
    search_spaces = {
        "RandomForest": {
            "model": RandomForestRegressor(random_state=random_state),
            "params": {
                "n_estimators": [200, 300, 500],
                "max_depth": [10, 20, 30, None],
                "min_samples_leaf": [1, 2, 4]
            }
        },
        "SVR": {
            "model": SVR(),
            "params": {
                "C": [0.1, 1, 10],
                "gamma": ["scale", "auto"],
                "kernel": ["rbf", "linear"]
            }
        }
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

    for name, space in search_spaces.items():
        print(f"[REGRESSION] Training {name} with RandomizedSearchCV ...")
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", space["model"])
        ])
        rand_search = RandomizedSearchCV(
            pipe, 
            param_distributions={f"model__{k}": v for k, v in space["params"].items()},
            n_iter=10, cv=kf, scoring="neg_mean_absolute_error",
            random_state=random_state, n_jobs=-1, verbose=0
        )
        rand_search.fit(X, y)
        best_model = rand_search.best_estimator_
        print(f"  Best params: {rand_search.best_params_}")
        
        # CV预测得分
        y_pred = rand_search.predict(X)
        mae = mean_absolute_error(y, y_pred)
        rmse = mean_squared_error(y, y_pred) ** 0.5
        r2 = r2_score(y, y_pred)

        print(f"  MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

        models[name] = best_model
        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "best_params": rand_search.best_params_}

        # 保存特征重要性
        if hasattr(best_model.named_steps["model"], "feature_importances_"):
            importances = pd.Series(best_model.named_steps["model"].feature_importances_, index=X.columns)
            importances = importances.sort_values(ascending=False)
            importances.to_csv(os.path.join(EDA_DIR, f"{name}_feature_importances.csv"))
            print(f"[SAVE] Feature importances for {name} saved to {name}_feature_importances.csv")

            # 绘制重要性条形图
            plt.figure(figsize=(6,4))
            importances.head(15).plot(kind="barh")
            plt.title(f"{name} Top 15 Feature Importances")
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(FIGS_DIR, f"{name}_feature_importances.png"), dpi=300)
            plt.close()
            print(f"[SAVE] Feature importance plot for {name} saved to {name}_feature_importances.png")

        # SHAP解释（只对树模型）
        if name in ["RandomForest", "XGBoost"]:
            print(f"[REGRESSION] Computing SHAP values for {name} ...")
            explainer = shap.TreeExplainer(best_model.named_steps["model"])
            shap_values = explainer.shap_values(X)
            shap_df = pd.DataFrame(shap_values, columns=X.columns)
            shap_df.to_csv(os.path.join(EDA_DIR, f"{name}_shap_values.csv"), index=False)
            print(f"[SAVE] SHAP values for {name} saved to {name}_shap_values.csv")

            shap.summary_plot(shap_values, X, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(FIGS_DIR, f"{name}_shap_summary.png"), dpi=300)
            plt.close()
            print(f"[SAVE] SHAP summary plot for {name} saved to {name}_shap_summary.png")

    # 保存所有模型性能指标
    with open(os.path.join(RESULTS_DIR, "regression_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVE] Regression metrics saved to regression_metrics.json")

    return models, results

def main(input_file):
    print(f"[MAIN] Loading data from {input_file} ...")
    df = pd.read_csv(input_file)

    # 生成分类标签
    df["is_metal"] = make_is_metal_label(df, threshold=0.1)

    # 准备特征和标签
    features = df.select_dtypes(include=["number"]).drop(columns=["band_gap", "is_metal"])
    y_class = df["is_metal"]

    # 分类训练
    clf = train_classification(features, y_class)

    # 用分类模型预测过滤非金属样本
    y_class_pred = clf.predict(features)
    nonmetal_mask = (y_class_pred == 0)
    print(f"[MAIN] {nonmetal_mask.sum()} non-metal samples predicted out of {len(y_class_pred)} total.")

    # 回归只用非金属样本
    X_reg = features.loc[nonmetal_mask]
    y_reg = df.loc[nonmetal_mask, "band_gap"]

    if len(X_reg) < 10:
        print("[WARN] 非金属样本数量较少，可能影响回归效果。")

    # 回归训练和模型对比
    models, metrics = train_regression_models(X_reg, y_reg)

    # 保存模型（可选：用joblib）
    import joblib
    
    models_dir = os.path.join(BASE_DIR, "results", "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # 保存分类模型
    joblib.dump(clf, os.path.join(models_dir, "classifier_rf.joblib"))
    
    # 保存回归模型
    for name, model in models.items():
        joblib.dump(model, os.path.join(models_dir, f"regressor_{name}.joblib"))
    
    print(f"[SAVE] Models saved to {models_dir}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full metal classification + non-metal band gap regression")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_DIR, "features.csv"),
                        help="Input CSV file with features and band_gap")
    args = parser.parse_args()
    main(args.input)
