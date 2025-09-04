#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
EDA_DIR = os.path.join(DATA_DIR, "eda")
FIGS_DIR = os.path.join(BASE_DIR, "results", "figs")

os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)

def save_plot_and_csv(fig, csv_df, name):
    fig_path = os.path.join(FIGS_DIR, f"{name}.png")
    csv_path = os.path.join(EDA_DIR, f"{name}.csv")

    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    csv_df.to_csv(csv_path, index=False)

    print(f"Saved {name}.png and {name}.csv")

def find_best_feature(cols, keywords):
    """
    根据关键词列表，找最匹配的列名（第一个包含任一关键词的列）
    """
    cols_lower = [c.lower() for c in cols]
    for kw in keywords:
        for col, col_low in zip(cols, cols_lower):
            if kw in col_low:
                return col
    return None

def main(input_file):
    print(f"Loading features from {input_file} ...")
    df = pd.read_csv(input_file)

    # band_gap 直方图
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["band_gap"], bins=40, kde=True, color="dodgerblue", ax=ax)
    ax.set_xlabel("Band Gap (eV)")
    ax.set_title("Band Gap Distribution")
    fig.tight_layout()

    counts, bins = np.histogram(df["band_gap"], bins=40)
    hist_df = pd.DataFrame({
        "bin_left": bins[:-1],
        "bin_right": bins[1:],
        "count": counts
    })
    save_plot_and_csv(fig, hist_df, "bandgap_hist")

    # 自动寻找代表特征列
    cols = df.columns.tolist()
    features_to_plot = {
        "average electronegativity": ["avg_electronegativity", "mean electronegativity"],
        "max electronegativity difference": ["max electronegativity difference", "range electronegativity", "max_electronegativity_difference", "range_electronegativity"],
        "average atomic number": ["avg_atomic_number", "mean atomic number", "avg_atomicweight", "mean atomicweight", "mean atomicweight", "mean atomic weight"]
    }

    found_features = {}
    for feat_name, keywords in features_to_plot.items():
        col = find_best_feature(cols, keywords)
        if col is None:
            print(f"WARNING: Could not find column for {feat_name}")
        else:
            found_features[feat_name] = col

    # 画散点图
    for feat_name, col_name in found_features.items():
        print(f"Plotting Band Gap vs {feat_name} ({col_name})")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.scatterplot(x=df[col_name], y=df["band_gap"], alpha=0.6, ax=ax)
        ax.set_xlabel(feat_name)
        ax.set_ylabel("Band Gap (eV)")
        ax.set_title(f"Band Gap vs {feat_name}")
        fig.tight_layout()

        scatter_df = df[[col_name, "band_gap"]].copy()
        scatter_df.columns = [feat_name.replace(" ", "_"), "band_gap"]
        save_plot_and_csv(fig, scatter_df, f"{col_name.replace(' ', '_')}_vs_bandgap")

    # 相关矩阵（features vs band_gap）
    print("Computing correlations...")
    numeric_df = df.select_dtypes(include=["number"])
    corr_with_bg = numeric_df.corr()["band_gap"].drop("band_gap").sort_values(key=abs, ascending=False)
    print("Top correlated features with band_gap:")
    print(corr_with_bg.head(10))

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, square=True,
                cbar_kws={"shrink": 0.7}, xticklabels=False, yticklabels=False, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()

    corr_df = numeric_df.corr()
    save_plot_and_csv(fig, corr_df, "feature_correlation_matrix")

    # PCA 降维并可视化
    print("Performing PCA...")
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(numeric_df.drop(columns=["band_gap"]))

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=df["band_gap"], cmap="viridis", s=15, alpha=0.8)
    fig.colorbar(sc, ax=ax, label="Band Gap (eV)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA projection colored by Band Gap")
    fig.tight_layout()

    pca_df = pd.DataFrame(pcs, columns=["PC1", "PC2"])
    pca_df["band_gap"] = df["band_gap"]
    save_plot_and_csv(fig, pca_df, "pca_bandgap")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robust EDA with plots and CSV saves")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_DIR, "features.csv"),
                        help="Input CSV of features (default: features.csv)")
    args = parser.parse_args()

    main(args.input)
