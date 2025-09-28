import os
import argparse
import pandas as pd

from data import make_dataset, data_preprocessing
from utils import paths


def run_preprocess(raw_dataset_path):
    # 1. Make / refresh raw dataset
    if os.path.exists(raw_dataset_path):
        print(f"📂 Found existing dataset at {raw_dataset_path}. Loading it...")
        raw_df = pd.read_csv(raw_dataset_path, index_col=0, parse_dates=True)
    else:
        print("📥 No dataset found. Downloading from yfinance...")
        raw_df = make_dataset.build_full_dataset()
        raw_df.to_csv(raw_dataset_path)
        print(f"✅ Raw dataset saved to {raw_dataset_path}")

    processed_df = data_preprocessing.preprocess_data(raw_dataset_path)
    print("✅ Data preprocessing completed.")
    print(f"🚀 Processed data saved to {paths.PROCESSED_DATA}")
    return processed_df


def run_train():
    # 👇 placeholder — later import train function from src/models/train.py
    print("📚 Training step not implemented yet.")
    # model = train_model(...)
    # return model


def run_predict():
    # 👇 placeholder — later import predict function from src/models/predict.py
    print("🔮 Prediction step not implemented yet.")
    # preds = predict_model(...)
    # return preds


def main():
    parser = argparse.ArgumentParser(description="Run the ML pipeline.")
    parser.add_argument(
        "--mode", choices=["preprocess", "train", "predict"], required=True,
        help="Which step of the pipeline to run."
    )
    parser.add_argument(
        "--raw_path", type=str, default=f"{paths.RAW_DATA}/full_cac40_macro_dataset.csv",
        help="Path to the raw dataset CSV"
    )
    args = parser.parse_args()

    print("🚀 Starting pipeline...")

    if args.mode == "preprocess":
        run_preprocess(args.raw_path)
    elif args.mode == "train":
        run_train()
    elif args.mode == "predict":
        run_predict()

    print("🏁 Pipeline finished.")


if __name__ == "__main__":
    main()
