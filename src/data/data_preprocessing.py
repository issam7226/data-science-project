import numpy as np
import pandas as pd
import time
from utils import paths
from utils.config import target_variable, explanatory_variables
import os
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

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



def datetime_indexation(data: pd.DataFrame) -> pd.DataFrame:
    dataset = data.copy()
    dataset["Date"] = pd.to_datetime(dataset["Date"], format="%Y-%m-%d")
    dataset.set_index("Date", inplace=True)
    dataset.sort_index(inplace=True)
    dataset = dataset.asfreq("B").fillna(method="ffill")
    return dataset



######## Feature Engineering Transformers ########


class AddRollingFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, window=3):
        self.window = window

    def fit(self, X, y=None):
        assert isinstance(X, pd.DataFrame), "Input must be a pandas DataFrame"
        assert self.window > 0, "Window size must be positive"
        return self

    def transform(self, X):
        X_rolled = X.rolling(window=self.window, min_periods=1).mean()
        X_rolled.columns = [f"{col}_rolling_mean_{self.window}" for col in X.columns]
        return pd.concat([X, X_rolled], axis=1)


class AddDeterministicVariables(BaseEstimator, TransformerMixin):
    def __init__(self, period=5):
        self.period = period
        self.first_index = None

    def fit(self, X):
        assert isinstance(X, pd.DataFrame), "Input must be a pandas DataFrame"
        assert isinstance(X.index, pd.DatetimeIndex), "DataFrame index must be a RangeIndex"

        self.first_index = X.index[0]

        return self  

    def transform(self, X):
        X["dayoftheweek"] = X.index.dayofweek
        X["month"] = X.index.month
        X["day_of_week"] = X.index.day

        for idx in X.index:
            X.loc[idx, "t"] =  (idx - self.first_index).days

        X["t_squared"] = X["t"] ** 2
        X["sin_t"] = np.sin(2 * np.pi * X["t"] / self.period)
        X["cos_t"] = np.cos(2 * np.pi * X["t"] / self.period)
        return X


 
class ShiftSeries(BaseEstimator, TransformerMixin):
    def __init__(self, lags=[1, 2, 3, 4, 5]):
        self.lags = lags
        self.columns_ = None
        self.history_ = None  # store last rows of train

    def fit(self, X, y=None):
        assert isinstance(X, pd.DataFrame), "X must be a pandas DataFrame"
        assert isinstance(X.index, pd.DatetimeIndex), "X index must be a DatetimeIndex"
        self.columns_ = X.columns if y is None else y.columns

        # Save the last max(lags) rows of X
        self.last_history_ = X.tail(max(self.lags)).copy()
        self.history_ = X.index
        return self

    def transform(self, X):
        assert isinstance(X, pd.DataFrame), "X must be a pandas DataFrame"

        # Decide whether to prepend history
        if self.history_ is not None and not X.index.equals(self.history_):
            X_concat = pd.concat([self.last_history_, X])
        else:            
            X_concat = X

        X_new = X.copy()
        for col in self.columns_:
            for lag in self.lags:
                shifted = X_concat[col].shift(lag).reindex(X.index)  # 🔑 reindex
                X_new[f"{col}_lag_{lag}"] = shifted
        return X_new


 



#### Run tests

def test_shift_series_continuity():
    # --- Create toy data ---
    X = pd.DataFrame({"y": range(1, 11)},  # values 1..10
                     index=pd.date_range("2023-01-01", periods=10, freq="D"))

    X_train = X.iloc[:7]  # rows 1..7
    X_test = X.iloc[7:]   # rows 8..10

    # --- Fit transformer ---
    ts = ShiftSeries(lags=[1, 2])
    ts.fit(X_train)

    X_train = ts.transform(X_train)
    # --- Transform test set ---
    X_test_transformed = ts.transform(X_test)

    # --- Assertions ---
    # Day 8 should have lag_1 = 7 (from train) and lag_2 = 6 (from train)
    assert X_test_transformed.loc["2023-01-08", "y_lag_1"] == 7
    assert X_test_transformed.loc["2023-01-08", "y_lag_2"] == 6

    # Day 9 should have lag_1 = 8 (from test) and lag_2 = 7
    assert X_test_transformed.loc["2023-01-09", "y_lag_1"] == 8
    assert X_test_transformed.loc["2023-01-09", "y_lag_2"] == 7

    # Day 10 should have lag_1 = 9, lag_2 = 8
    assert X_test_transformed.loc["2023-01-10", "y_lag_1"] == 9
    assert X_test_transformed.loc["2023-01-10", "y_lag_2"] == 8

    # --- Create toy dataset ---
    X = pd.DataFrame({"y": range(1, 11)},
                     index=pd.date_range("2023-01-01", periods=10, freq="D"))

    X_train = X.iloc[:7]  # days 1–7
    X_test = X.iloc[7:]   # days 8–10

    # --- Fit transformer ---
    transformer = ShiftSeries(lags=[1, 2])
    transformer.fit(X_train) 

    # Check history stored
    assert transformer.last_history_.shape[0] == max(transformer.lags)
    assert (transformer.last_history_.index == X_train.tail(max(transformer.lags)).index).all()

    # --- Transform training set ---
    X_train_t = transformer.transform(X_train)

    # Train transform: indices should match and lagged columns should have NaN for first rows
    assert (X_train_t.index == X_train.index).all()
    assert pd.isna(X_train_t.iloc[0]["y_lag_1"])
    assert pd.isna(X_train_t.iloc[1]["y_lag_2"])

    # --- Transform test set ---
    X_test_t = transformer.transform(X_test)

    # Test transform: indices should match
    assert (X_test_t.index == X_test.index).all()

    # Day 8 should have lag_1 = last row of train, lag_2 = second last row of train
    assert X_test_t.loc["2023-01-08", "y_lag_1"] == X_train.iloc[-1]["y"]
    assert X_test_t.loc["2023-01-08", "y_lag_2"] == X_train.iloc[-2]["y"]

    # Day 9 should lag off test values
    assert X_test_t.loc["2023-01-09", "y_lag_1"] == X_test.loc["2023-01-08", "y"]

    print("✅ test_time_series_shift_transformer passed!")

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

def test():
    test_date_features_extractor()
    test_shift_series_continuity()

if __name__ == "__main__":
    test()