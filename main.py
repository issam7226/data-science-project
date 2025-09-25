# src/main.py

import os
import pandas as pd

from data import make_dataset
from utils import paths


def main():
    print("🚀 Starting pipeline...")

    raw_dataset_path = f"{paths.RAW_DATA}/full_cac40_macro_dataset.csv"

    # 1. Make / refresh raw dataset
    if os.path.exists(raw_dataset_path):
        print(f"📂 Found existing dataset at {raw_dataset_path}. Loading it...")
        raw_df = pd.read_csv(raw_dataset_path, index_col=0, parse_dates=True)
    else:
        print("📥 No dataset found. Downloading from yfinance...")
        raw_df = make_dataset.build_full_dataset()
        raw_df.to_csv(raw_dataset_path)
        print(f"✅ Raw dataset saved to {raw_dataset_path}")


if __name__ == "__main__":
    main()
