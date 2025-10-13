import numpy as np
import pandas as pd
import time
from utils.config import explanatory_variables
import os
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from utils.config import explanatory_variables
from data.data_preprocessing import AddDeterministicVariables  # If this is a custom transformer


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
    def __init__(self, period=5, tendencies=None, indicators=None):
        """
        period : int
            Period for seasonal sin/cos terms
        tendencies : list or None
            Which trend/seasonal features to add, e.g. ["t", "t_squared", "sin_t", "cos_t"]
        indicators : list or None
            Which calendar indicators to add, e.g. ["dayofweek", "month", "day"]
        """
        self.period = period
        self.tendencies = tendencies or ["t", "t_squared", "sin_t", "cos_t"]
        self.indicators = indicators or ["dayofweek", "month", "day"]
        self.first_index = None

        self.functions_map = {
            "t": lambda t: t,
            "t_squared": lambda t: np.square(t),
            "sin_t": lambda t: np.sin(2 * np.pi * t / self.period),
            "cos_t": lambda t: np.cos(2 * np.pi * t / self.period),
        }

    def fit(self, X, y=None):
        assert isinstance(X, pd.DataFrame), "Input must be a pandas DataFrame"
        assert isinstance(X.index, pd.DatetimeIndex), "DataFrame index must be a DatetimeIndex"
        self.first_index = X.index[0]
        return self

    def transform(self, X, y=None):
        X = X.copy()  # avoid modifying original dataframe

        # Create t = number of days since start
        t_values = (X.index - self.first_index).days

        # Add trend/seasonality
        for tendency in self.tendencies:
            if tendency in self.functions_map:
                X[tendency] = self.functions_map[tendency](t_values)

        # Add calendar indicators
        for indicator in self.indicators:
            if indicator == "dayofweek":
                X["dayofweek"] = X.index.dayofweek
            elif indicator == "month":
                X["month"] = X.index.month
            elif indicator == "day":
                X["day"] = X.index.day

        return X


class ShiftSeries(BaseEstimator, TransformerMixin):
    def __init__(self, lags=[1, 2, 3, 4, 5]):
        self.lags = lags
        self.y_name_ = None
        self.y_full_ = None

    def fit(self, X, y):
        assert isinstance(X, pd.DataFrame), "X must be a pandas DataFrame"
        assert isinstance(X.index, pd.DatetimeIndex), "X index must be a DatetimeIndex"
        assert isinstance(y, (pd.Series, pd.DataFrame)), "y must be Series or DataFrame"
        assert len(X) == len(y), "X and y must have the same length"

        if isinstance(y, pd.Series):
            self.y_name_ = y.name or "y"
            y_df = y.to_frame()
        else:
            if y.shape[1] != 1:
                raise ValueError("Only single-output y supported")
            self.y_name_ = y.columns[0]
            y_df = y.copy()

        y_df = y_df.copy()
        y_df.index = X.index  # align index
        self.y_full_ = y_df

        return self

    def transform(self, X, y=None):
        assert isinstance(X, pd.DataFrame), "X must be a pandas DataFrame"

        X_new = X.copy()

        for lag in self.lags:
            lagged_series = self.y_full_.shift(-lag)
            lagged_series = lagged_series.reindex(X.index)  # align properly
            X_new[f"{self.y_name_}_lag_{lag}"] = lagged_series
   
        return X_new



 



#### Run tests
import pytest
from sklearn.utils.validation import check_is_fitted

def test_shift_series_transformer():
    # Create a toy dataset
    date_index = pd.date_range("2021-01-01", periods=10, freq="D")
    X = pd.DataFrame({"feature": np.arange(10)}, index=date_index)
    y = pd.Series(np.arange(10) * 10, index=date_index, name="target")

    # Instantiate transformer
    transformer = ShiftSeries(lags=[1, 2, 3])

    # --- Test fit ---
    transformer.fit(X, y)
    # Check that y_full_ is stored correctly
    assert isinstance(transformer.y_full_, pd.DataFrame)
    assert transformer.y_full_.shape[0] == len(X)
    assert transformer.y_name_ == "target"

    # --- Test transform ---
    X_transformed = transformer.transform(X)
    assert X_transformed.isna().sum().sum() != len(y)
    print(X_transformed)
    # Original features must be preserved
    assert "feature" in X_transformed.columns
    # Lagged features must be added
    for lag in [1, 2, 3]:
        colname = f"target_lag_{lag}"
        assert colname in X_transformed.columns
        # Check correctness of lagging
        expected = y.shift(lag).reindex(X.index)
        pd.testing.assert_series_equal(
            X_transformed[colname], expected, check_names=False
        )

    # --- Test edge cases ---
    # y as DataFrame
    y_df = y.to_frame()
    transformer.fit(X, y_df)
    X_transformed = transformer.transform(X)
    assert all(f"target_lag_{lag}" in X_transformed.columns for lag in [1, 2, 3])

    # Incorrect input type for X
    with pytest.raises(AssertionError):
        transformer.fit(np.arange(10), y)

    # Incorrect input type for y
    with pytest.raises(AssertionError):
        transformer.fit(X, np.arange(10))

    # y with multiple columns
    with pytest.raises(ValueError):
        transformer.fit(X, pd.DataFrame({"a": y, "b": y}))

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
    test_shift_series_transformer()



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

if __name__ == "__main__":
    test()