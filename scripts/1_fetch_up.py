#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import pandas as pd
from mp_api.client import MPRester
from pymatgen.core import Composition

# 获取项目根目录（scripts 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)  # 确保 data 文件夹存在

def fetch_data(sample=False, sample_size=200):
    api_key = os.getenv("MP_API_KEY")
    if not api_key:
        raise ValueError("MP_API_KEY not found in environment variables.")

    with MPRester(api_key) as m:
        print("Fetching data from Materials Project (auto-paging)...")
        docs = m.materials.summary.search(
            band_gap=(0.01, None),  # band gap > 0.01 eV
            fields=[
                "material_id", "formula_pretty", "elements",
                "band_gap", "density", "volume", "energy_above_hull",
                "total_magnetization", "nsites"
            ],
            chunk_size=1000
        )

        data = [doc.dict() for doc in docs]
        df = pd.DataFrame(data)

    # Add reduced formula
    df["reduced_formula"] = df["formula_pretty"].apply(
        lambda f: Composition(f).reduced_formula
    )

    # Drop duplicates
    df = df.drop_duplicates(subset=["reduced_formula"]).reset_index(drop=True)

    if sample:
        df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(drop=True)
        output_path = os.path.join(DATA_DIR, "mp_sample_small.csv")
    else:
        output_path = os.path.join(DATA_DIR, "mp_raw.csv")

    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path} with {len(df)} entries.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch materials data from Materials Project API.")
    parser.add_argument("--sample", action="store_true", help="Fetch small sample data (default 200 rows).")
    parser.add_argument("--sample_size", type=int, default=200, help="Number of rows in sample mode.")
    args = parser.parse_args()

    fetch_data(sample=args.sample, sample_size=args.sample_size)
