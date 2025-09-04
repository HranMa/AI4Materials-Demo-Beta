#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIGS_DIR = os.path.join(BASE_DIR, "results", "figs")
os.makedirs(FIGS_DIR, exist_ok=True)

def main(input_file):
    print(f"Loading features from {input_file} ...")
    df = pd.read_csv(input_file)
    
    # band_gap直方图
    plt.figure(figsize=(6,4))
    sns.histplot(df["band_gap"], bins=40, kde=True, color="dodgerblue")
    plt.xlabel("Band Gap (eV)")
    plt.title("Band Gap Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "bandgap_hist.png"), dpi=300)
    plt.close()
    
    # 代表性特征散点图
    features_to_plot = {
        "average electronegativity": None,
        "max electronegativity difference": None,
        "average atomic number": None,
    }
    
    for col in df.columns:
        col_low = col.lower().replace(" ", "")
        if "meanelectronegativity" in col_low and features_to_plot["average electronegativity"] is None:
            features_to_plot["average electronegativity"] = col
        if "rangeelectronegativity" in col_low and features_to_plot["max electronegativity difference"] is None:
            features_to_plot["max electronegativity difference"] = col
        if "meanatomicnumber" in col_low and features_to_plot["average atomic number"] is None:
            features_to_plot["average atomic number"] = col
    
    for feat_name, col_name in features_to_plot.items():
        if col_name is None:
            print(f"WARNING: Could not find column for {feat_name}")
            continue
        plt.figure(figsize=(5,4))
        sns.scatterplot(x=df[col_name], y=df["band_gap"], alpha=0.6)
        plt.xlabel(feat_name)
        plt.ylabel("Band Gap (eV)")
        plt.title(f"Band Gap vs {feat_name}")
        plt.tight_layout()
        fname = col_name.replace(" ", "_") + "_vs_bandgap.png"
        plt.savefig(os.path.join(FIGS_DIR, fname), dpi=300)
        plt.close()

    # 相关矩阵（features vs band_gap）
    print("Computing correlations...")
    numeric_df = df.select_dtypes(include=["number"])
    corr_with_bg = numeric_df.corr()["band_gap"].drop("band_gap").sort_values(key=abs, ascending=False)
    print("Top correlated features with band_gap:")
    print(corr_with_bg.head(10))
    
    plt.figure(figsize=(8,6))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, square=True,
                cbar_kws={"shrink": 0.7}, xticklabels=False, yticklabels=False)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "feature_correlation_matrix.png"), dpi=300)
    plt.close()

    # PCA 降维并可视化
    print("Performing PCA...")
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(numeric_df.drop(columns=["band_gap"]))
    
    plt.figure(figsize=(7,6))
    sc = plt.scatter(pcs[:,0], pcs[:,1], c=df["band_gap"], cmap="viridis", s=15, alpha=0.8)
    plt.colorbar(sc, label="Band Gap (eV)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA projection colored by Band Gap")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "pca_bandgap.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basic EDA on composition features and band gap")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_DIR, "features.csv"),
                        help="Input CSV of features (default: features.csv)")
    args = parser.parse_args()
    
    main(args.input)
