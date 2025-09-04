#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGS_DIR = os.path.join(RESULTS_DIR, "figs")
os.makedirs(FIGS_DIR, exist_ok=True)

def featurize(input_file, output_file):
    start_time = time.time()
    print(f"Loading data from {input_file} ...")
    df = pd.read_csv(input_file)

    if "reduced_formula" not in df.columns:
        raise ValueError("Input CSV must contain 'reduced_formula' column.")

    print("Initializing ElementProperty featurizer (Magpie)...")
    ep_feat = ElementProperty.from_preset(preset_name="magpie")

    print("Converting formulas to Composition objects...")
    compositions = [Composition(f) for f in df["reduced_formula"]]

    print("Featurizing compositions...")
    features_df = ep_feat.featurize_dataframe(
        pd.DataFrame({"composition": compositions}),
        col_id="composition"
    )

    features_df["band_gap"] = df["band_gap"].values
    features_df.to_csv(output_file, index=False)
    print(f"Features saved to {output_file} with shape {features_df.shape}")

    # 统计信息
    numeric_df = features_df.select_dtypes(include=["number"])
    missing_counts = numeric_df.isnull().sum().sum()
    print(f"Number of numeric features: {numeric_df.shape[1]}")
    print(f"Total missing values: {missing_counts}")
    print(f"Featurization time: {time.time() - start_time:.2f} seconds")

    # 热图
    print("Generating feature correlation heatmap...")
    top_features = numeric_df.corr().abs().mean().sort_values(ascending=False).head(20).index
    plt.figure(figsize=(12, 10))
    sns.heatmap(numeric_df[top_features].corr(), annot=False, cmap="coolwarm", center=0)
    plt.title("Top 20 Feature Correlation Heatmap")
    plt.tight_layout()
    fig_path = os.path.join(FIGS_DIR, "feature_corr.png")
    plt.savefig(fig_path, dpi=300)
    print(f"Correlation heatmap saved to {fig_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Featurize composition data using matminer (Magpie preset).")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_DIR, "mp_sample_small.csv"),
                        help="Path to input CSV file (default: mp_sample_small.csv)")
    parser.add_argument("--output", type=str, default=os.path.join(DATA_DIR, "features.csv"),
                        help="Path to save output features CSV")
    args = parser.parse_args()

    featurize(args.input, args.output)
