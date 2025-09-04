#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ====== 路径设置 ======
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGS_DIR = os.path.join(RESULTS_DIR, "figs")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)

def main(input_file):
    print(f"[TRAIN] Loading features from {input_file} ...")
    df = pd.read_csv(input_file)

    # 删除 band_gap 和非数值列
    X = df.select_dtypes(include=["number"]).drop(columns=["band_gap"])
    y = df["band_gap"]

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 训练模型
    print("[TRAIN] Training RandomForestRegressor ...")
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)

    # 计算指标
    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
        "R2": r2_score(y_test, y_pred)
    }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[TRAIN] Metrics saved to metrics.json: {metrics}")

    # 绘制 Parity Plot
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.6)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_xlabel("True Band Gap (eV)")
    ax.set_ylabel("Predicted Band Gap (eV)")
    ax.set_title("Parity Plot")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "parity_plot.png"), dpi=300)
    plt.close(fig)

    # 特征重要性
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    importances.head(15).plot(kind="barh", ax=ax)
    ax.set_title("Top 15 Feature Importances")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "feature_importances.png"), dpi=300)
    plt.close(fig)

    # ====== SHAP 解释 ======
    print("[TRAIN] Computing SHAP values ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    shap_df = pd.DataFrame(shap_values, columns=X.columns)
    shap_df.to_csv(os.path.join(RESULTS_DIR, "shap_values.csv"), index=False)

    # SHAP Summary Plot
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "shap_summary.png"), dpi=300)
    plt.close()

    print(f"[TRAIN] SHAP results saved to shap_values.csv and shap_summary.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model on materials features")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_DIR, "features.csv"),
                        help="Input CSV of features (default: features.csv)")
    args = parser.parse_args()
    main(args.input)
