import os
import pandas as pd
from data import make_dataset
from utils.config import explanatory_variables, target_variables
from utils.paths import RAW_DATA
import numpy as np
from data.data_preprocessing import (
    datetime_indexation,
    preprocess_target_variables,
    build_full_pipeline,
    save_processed_data
)
from utils.paths import PROJECT_ROOT
from utils.config import hyperparam_grid_forall_instance as param_grid
from models.run_models import *

raw_dataset_path = RAW_DATA + "/full_cac40_macro_dataset.csv"

    # 1. Make / refresh raw dataset
if os.path.exists(raw_dataset_path):
    print(f"📂 Found existing dataset at {raw_dataset_path}. Loading it...")
    raw_df = pd.read_csv(raw_dataset_path, index_col=0, parse_dates=True).dropna(axis=1,how="all")
else:
    print("📥 No dataset found. Downloading from yfinance...")
    raw_df = make_dataset.build_full_dataset()
    raw_df.to_csv(raw_dataset_path)
    print(f"✅ Raw dataset saved to {raw_dataset_path}")


# Log transform explanatory variables
X = np.log(raw_df[explanatory_variables])
y = raw_df[target_variables]
# Train-test split (70%-30%)
split_idx = int(len(raw_df) * 0.7)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# datetime indexing
X_train = datetime_indexation(X_train, datetime_index=False)
X_test = datetime_indexation(X_test, datetime_index=False)
y_train = datetime_indexation(y_train, datetime_index=False)
y_test = datetime_indexation(y_test, datetime_index=False)

# preprocess targets
scalers, y_train_processed, y_test_processed = preprocess_target_variables(y_train, y_test)

# build full pipeline for X
full_pipeline = build_full_pipeline()
X_train_processed = full_pipeline.fit_transform(X_train, y_train_processed)
X_test_processed = full_pipeline.transform(X_test)

# save preprocessed data
save_processed_data(X_train_processed, X_test_processed, y_train_processed, y_test_processed)

# Liste des modèles à traiter
instances = param_grid.keys()

dict_values_pred = run_all_models(
    instances=instances,
    y_train_processed=y_train_processed,
    X_train_processed=X_train_processed,
    X_test_processed=X_test_processed,
    y_test_processed=y_test_processed,
    scalar=scalers,
    param_grid=param_grid,
    project_root=PROJECT_ROOT,
    y_test=y_test,
    y=y
)


def run_main():
        """
        Return 
        __________
        y_true : y_train + y_test,

        dict_values_pred : dict: Bnp prediction / Société prediction
        """
        return y,  dict_values_pred
