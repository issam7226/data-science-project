from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np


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