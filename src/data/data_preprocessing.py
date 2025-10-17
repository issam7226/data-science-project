import numpy as np
import pandas as pd
import time
from utils.config import explanatory_variables
import os
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from utils.config import explanatory_variables
from data.transformers import AddDeterministicVariables


######### Basic Data Preprocessing Functions ########

def load_data(file_path):
    import pandas as pd
    start = time.time()
    dataset = pd.read_csv(file_path)
    end = time.time()
    print(f"Data loaded in {end - start:.2f} seconds.")
    return dataset


def normalize_data(dataset):
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(dataset)
    return scaled_data



def datetime_indexation(data: pd.DataFrame, datetime_index: bool = True) -> pd.DataFrame:
    dataset = data.copy()
    if datetime_index:
        dataset["Date"] = pd.to_datetime(dataset["Date"], format="%Y-%m-%d")
        dataset.set_index("Date", inplace=True)
    dataset.sort_index(inplace=True)
    dataset = dataset.asfreq("B").fillna(method="ffill")
    return dataset



def test_date_features_extractor():
    idx = pd.date_range("2025-01-01", periods=18, freq="D")
    df = pd.DataFrame({"price": np.arange(18)*100}, index=idx)

    transformer = AddDeterministicVariables()
    result = transformer.fit_transform(df)

    assert result.loc[idx[2], "t_squared"] == 4 
    assert len(result) == len(df)
    assert result.loc[idx[15], "t"] == 15.0
    assert all(col in result.columns for col in ["t", "t_squared", "sin_t", "cos_t"])

    print("All tests passed!")



def preprocess_target_variables(y_train: pd.DataFrame, y_test: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Fit MinMaxScaler per target, transform log of y values.
    Returns scalers dict, y_train_processed, y_test_processed
    """
    scalers = {}
    y_train_processed = pd.DataFrame(index=y_train.index, columns=y_train.columns)
    y_test_processed = pd.DataFrame(index=y_test.index, columns=y_test.columns)

    for col in y_train.columns:
        scaler = MinMaxScaler().set_output(transform="pandas")
        scalers[col] = scaler
        y_train_processed[col] = scaler.fit_transform(np.log(y_train[[col]]))
        y_test_processed[col] = scaler.transform(np.log(y_test[[col]]))

    return scalers, y_train_processed, y_test_processed


def build_full_pipeline(period=5):
    """
    Build the preprocessing pipeline for explanatory variables.
    Includes deterministic variables, scaling, encoding, etc.
    """
    numeric_features = explanatory_variables
    bounded_features = ["sin_t", "cos_t"]
    features_to_bound = ["t", "t_squared"]
    categorical_features = ["dayofweek", "month", "day"]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    numeric_to_bound = Pipeline([
        ("Min_Max_Scaler", MinMaxScaler())
    ])

    bounded_transformer = "passthrough"

    categorical_transformer = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    processor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("bounded", bounded_transformer, bounded_features),
        ("Min_Max_Bounded", numeric_to_bound, features_to_bound),
        ("cat", categorical_transformer, categorical_features)
    ]).set_output(transform="pandas")

    full_pipeline = Pipeline([
        ("determinist", AddDeterministicVariables(period=period)),
        ("processor", processor)
    ])

    return full_pipeline


def save_processed_data(X_train_processed, X_test_processed, y_train_processed, y_test_processed, processed_dir="data/processed"):
    """
    Save preprocessed datasets to CSV files.
    """
    os.makedirs(processed_dir, exist_ok=True)

    X_train_processed.to_csv(os.path.join(processed_dir, "X_train_processed.csv"))
    X_test_processed.to_csv(os.path.join(processed_dir, "X_test_processed.csv"))
    y_train_processed.to_csv(os.path.join(processed_dir, "y_train_processed.csv"))
    y_test_processed.to_csv(os.path.join(processed_dir, "y_test_processed.csv"))

    print(f"✅ Preprocessed data saved in {processed_dir}")

