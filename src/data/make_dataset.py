# src/data/make_dataset.py

import os
import yfinance as yf
import pandas as pd
from utils import config, paths

def download_cac40_data(start=config.DEFAULT_START, end=config.DEFAULT_END):
    """Download CAC40 close prices from yfinance"""
    data_ = yf.download(list(config.cac40_tickers.keys()), start=start, end=end, interval="1d")["Close"]
    data_.columns = list(config.cac40_tickers.values())
    return data_

def download_macro_data(start=config.DEFAULT_START, end=config.DEFAULT_END):
    """Download macroeconomic indicators (oil, gold, etc.)"""
    data_ = yf.download(list(config.macro_tickers.keys()), start=start, end=end)["Close"]
    data_.columns = list(config.macro_tickers.values())
    return data_

def download_bond_data(start=config.DEFAULT_START, end=config.DEFAULT_END):
    """Download bond yields"""
    data_ = yf.download(list(config.bond_tickers.keys()), start=start, end=end)["Close"]
    data_.columns = list(config.bond_tickers.values())
    return data_

def build_full_dataset(start=config.DEFAULT_START, end=config.DEFAULT_END):
    """Combine CAC40 and macro data into one dataset"""
    cac40 = download_cac40_data(start, end)
    macro = download_macro_data(start, end)
    bond = download_bond_data(start, end)
    full = pd.concat([cac40, macro, bond], axis=1)
    os.makedirs(paths.RAW_DATA, exist_ok=True)
    save_path = os.path.join(paths.RAW_DATA, "full_cac40_macro_dataset.csv")
    full.dropna(axis=1).to_csv(save_path)
    print(f"✅ Dataset saved to: {save_path}")
    return full

if __name__ == "__main__":
    df = build_full_dataset().dropna(axis=1,how='all')
    os.makedirs(paths.RAW_DATA, exist_ok=True)
    save_path = os.path.join(paths.RAW_DATA, "full_cac40_macro_dataset.csv")
    df.dropna(axis=1).to_csv(save_path)
    print(f"✅ Dataset saved to: {save_path}")
