import numpy as np
import pandas as pd
import time
from utils import paths
from utils.config import target_variable, explanatory_variables
import os

from sklearn.base import BaseEstimator, TransformerMixin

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



class AddDeterministicVariables(BaseEstimator, TransformerMixin):
    def __init__(self, period=5):
        self.period = period
        self.first_index = None
        self.range_index = None

    def fit(self, X):
        assert isinstance(X, pd.DataFrame), "Input must be a pandas DataFrame"
        assert isinstance(X.index, pd.DatetimeIndex), "DataFrame index must be a RangeIndex"

        self.first_index = X.index[0]
       # print(f"First index: {self.first_index}") 
        return self  

    def transform(self, X):

        X = X.copy() 

        for idx in X.index:
            X.loc[idx, "t"] =  (idx - self.first_index).days

        X["t_squared"] = X["t"] ** 2
        X["sin_t"] = np.sin(2 * np.pi * X["t"] / self.period)
        X["cos_t"] = np.cos(2 * np.pi * X["t"] / self.period)
        return X

def test_date_features_extractor():
    idx = pd.date_range("2025-01-01", periods=3, freq="D")
    df = pd.DataFrame({"price": [100, 101, 102]}, index=idx)

    transformer = AddDeterministicVariables()
    result = transformer.fit_transform(df)

    assert result.loc[idx[2], "t_squared"] == 4 
    assert len(result) == len(df)
    assert all(col in result.columns for col in ["t", "t_squared", "sin_t", "cos_t"])

    print("All tests passed!")

test_date_features_extractor()
 
def adterminist_function(dataset):
    assert isinstance(dataset, pd.DataFrame), "Input must be a pandas DataFrame"
    dataset = dataset.copy()
    dataset["t"] = np.arange(len(dataset))
    dataset["t_squared"] = dataset["t"]**2
    dataset["sin_t"] = np.sin(2 * np.pi * dataset["t"] / 5)
    dataset["cos_t"] = np.cos(2 * np.pi * dataset["t"] / 5)
    return dataset

def shift_series(serie):
    """ This function creates 4 new columns of lag 1 to 4 relatively to the input serie """
    assert isinstance(serie, pd.Series), "Input must be a pandas Series"
    shifted_data = pd.DataFrame()
    for lag in range(1, 4):
        shifted_data[f"{serie.name}_lag_{lag}"] = serie.shift(lag)
    return shifted_data

def holidays_days(dataset):
    assert isinstance(dataset, pd.DataFrame), "Input must be a pandas DataFrame"
    assert isinstance(dataset.index, pd.DatetimeIndex), "DataFrame index must be a DatetimeIndex"
    dataset["dayoftheweek"] = dataset.index.dayofweek
    dataset["month"] = dataset.index.month
    dataset["day_of_week"] = dataset.index.day

def datetime_indexation(dataset):
    dataset["Date"] = pd.to_datetime(dataset["Date"], format="%Y-%m-%d")
    dataset.set_index("Date", inplace=True)
    dataset.sort_index(inplace=True)
    dataset = dataset.asfreq("B").fillna(method="ffill")

def complete_dataset(dataset):

    assert isinstance(dataset, pd.DataFrame), "Input must be a pandas DataFrame"
    dataset = dataset.copy()
    holidays_days(dataset)
    #dataset = add_determinist_function(dataset)
    dataset = pd.concat([dataset, shift_series(dataset[target_variable])], axis=1)
    dataset.loc[dataset.isna()] = 0

    patterns_indicators = [col for col in dataset.columns if col not in target_variable]
    explanatory_variables.append(patterns_indicators)
    with open("config.py", "a") as f:  # append mode
        f.write(f"\nremaining_cols = {explanatory_variables}\n")
    
    return dataset

def preprocess_data(file_path):
    start = time.time()
    raw_data = load_data(file_path)
    datetime_indexation(raw_data)
    raw_data[target_variable] = np.log1p(raw_data[target_variable])
    raw_data[target_variable] = normalize_data(raw_data[target_variable])
    processed_dataset = complete_dataset(raw_data)
    end = time.time()
    print(f"Data preprocessed in {end - start:.2f} seconds.")

    os.makedirs(paths.PROCESSED_DATA, exist_ok=True)
    save_path = os.path.join(paths.PROCESSED_DATA, "full_dataset_processed.csv")
    processed_dataset.to_csv(save_path)
    return processed_dataset

#if __name__ == "__main__":
    #df = preprocess_data(os.pardir(paths.RAW_DATA, "full_cac40_macro_dataset.csv"))
    #os.makedirs(paths.RAW_DATA, exist_ok=True)
    #save_path = os.path.join(paths.RAW_DATA, "full_cac40_macro_dataset.csv")
    #df.to_csv(save_path)
    #print(f"✅ Dataset saved to: {save_path}")