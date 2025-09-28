import pandas as pd
import os

def load_data(file_path):
    if not file_path.endswith('.csv'):
        raise ValueError("Currently only CSV files are supported.")
    elif not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    else:
        data = pd.read_csv(file_path)
        return data