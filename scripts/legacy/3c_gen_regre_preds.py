#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

def main():
    features_file = os.path.join(DATA_DIR, "features.csv")
    print(f"[LOAD] Reading features from {features_file}")
    df = pd.read_csv(features_file)

    # 生成金属分类标签（没用，只做预测）
    # 取除 band_gap 和 is_metal 外的所有数值型特征
    feature_cols = df.select_dtypes(include=["number"]).columns.drop(["band_gap"], errors='ignore')

    X = df[feature_cols]

    # 1. 加载分类模型，预测金属/非金属
    clf_path = os.path.join(MODELS_DIR, "classifier_rf.joblib")
    clf = joblib.load(clf_path)
    print(f"[LOAD] Loaded classification model from {clf_path}")

    y_class_pred = clf.predict(X)
    nonmetal_mask = (y_class_pred == 0)
    print(f"[INFO] Predicted {nonmetal_mask.sum()} non-metal samples out of {len(y_class_pred)} total.")

    X_nonmetal = X.loc[nonmetal_mask]
    y_true = df.loc[nonmetal_mask, "band_gap"]

    # 2. 加载所有回归模型，做预测
    preds = {}
    for model_name in ["RandomForest", "XGBoost", "SVR"]:
        model_file = os.path.join(MODELS_DIR, f"regressor_{model_name}.joblib")
        try:
            model = joblib.load(model_file)
            print(f"[LOAD] Loaded regression model {model_name} from {model_file}")
            preds[model_name] = model.predict(X_nonmetal)
        except FileNotFoundError:
            print(f"[WARN] Model file {model_file} not found, skipping {model_name}.")

    # 3. 组装结果表格
    df_results = X_nonmetal.copy()
    df_results["true_band_gap"] = y_true.values
    for name, pred_vals in preds.items():
        df_results[f"pred_band_gap_{name}"] = pred_vals

    out_file = os.path.join(RESULTS_DIR, "regression_predictions.csv")
    df_results.to_csv(out_file, index=False)
    print(f"[SAVE] Regression predictions saved to {out_file}")

if __name__ == "__main__":
    main()
