import pandas as pd
import numpy as np
import os
from utils.paths import PROJECT_ROOT
from prophet import Prophet  # Prophet import correct

def expanding_monthly_forecast(model, X_train, y_train, X_test, y_test, param={}):
    """
    Expanding forecast month by month, even if index is daily.
    Works for sklearn-like models and Prophet.

    - Starts forecasting from the first day of y_test.
    - Expands month by month.
    - Ensures y_pred has exactly the same length and index as y_test.
    """

    preds = []

    # Initialize history
    X_hist, y_hist = X_train.copy(), y_train.copy()

    # --- Identify monthly boundaries from y_test ---
    test_months = sorted(set((d.year, d.month) for d in y_test.index))

    # --- Loop through each month in test set ---
    for i, (year, month) in enumerate(test_months):
        # Days belonging to this month
        mask_month = (y_test.index.year == year) & (y_test.index.month == month)
        y_curr = y_test.loc[mask_month]

        # If no days, skip (shouldn't happen)
        if y_curr.empty:
            continue

        if model.__name__ == Prophet.__name__:
            # Prophet only uses the time index
            df_hist = pd.DataFrame({
                "ds": y_hist.index,
                "y": y_hist.values.ravel()
            })

            model_ = model(**param)
            model_.fit(df_hist)

            df_future = pd.DataFrame({"ds": y_curr.index})
            forecast = model_.predict(df_future)
            y_pred = forecast["yhat"].values

        else:
            # sklearn-like model
            X_curr = X_test.loc[mask_month]
            model_ = model(**param)
            model_.fit(X_hist, np.ravel(y_hist))
            y_pred = model_.predict(X_curr).ravel()

        preds.append(pd.Series(y_pred, index=y_curr.index))

        # --- Expand training window ---
        if model.__name__ == Prophet.__name__:
            y_hist = pd.concat([y_hist, y_curr])
        else:
            X_hist = pd.concat([X_hist, X_curr])
            y_hist = pd.concat([y_hist, y_curr])

    # --- Combine all predictions ---
    y_pred_series = pd.concat(preds)

    # --- Handle missing final days (edge case) ---
    if len(y_pred_series) < len(y_test):
        missing_idx = y_test.index.difference(y_pred_series.index)
        if len(missing_idx) > 0:
            last_value = y_pred_series.iloc[-1]
            missing_preds = pd.Series([last_value] * len(missing_idx), index=missing_idx)
            y_pred_series = pd.concat([y_pred_series, missing_preds])
            y_pred_series = y_pred_series.sort_index()

    # --- Ensure perfect alignment with y_test ---
    y_pred_series = y_pred_series.reindex(y_test.index)
    y_pred_series.name = model.__name__

    # --- Save results ---
    result_path = os.path.join(PROJECT_ROOT, "result", model.__name__)
    os.makedirs(result_path, exist_ok=True)

    prediction_results = pd.DataFrame({
        "ds": y_pred_series.index,
        "y_pred": y_pred_series.values
    })
    prediction_results.to_csv(os.path.join(result_path, "prediction_results.csv"), index=False)

    return y_pred_series


def EWA(df_predict_all, y_true, eta=0.5, loss_func="squared"):
    """
    Exponential Weighted Average (EWA) for online prediction weighting.

    Parameters
    ----------
    df_predict_all : pd.DataFrame
        Predictions from different models.
        Columns = model names, index = timestamps (or sample indexes).
    y_true : pd.Series or np.array
        True target values, aligned with df_predict_all.index.
    eta : float
        Learning rate controlling weight adaptation speed.
    loss_func : str
        "absolute" or "squared", defines the loss function.

    Returns
    -------
    pd.Series
        Weighted prediction series.
    pd.DataFrame
        Weight evolution over time (models x time).
    """

    n_models = df_predict_all.shape[1]
    n_steps = len(y_true)

    # Initialize weights equally
    weights = np.ones(n_models) / n_models
    weights_history = pd.DataFrame(index=df_predict_all.index, columns=df_predict_all.columns)

    predictions = []

    for t in range(n_steps):
        preds_t = df_predict_all.iloc[t].values
        y_t = y_true.iloc[t][0]

        # Weighted prediction
        y_hat_t = np.dot(weights, preds_t)
        predictions.append(y_hat_t)

        # Record current weights
        weights_history.iloc[t] = weights

        # Loss calculation
        if loss_func == "absolute":
            losses = np.abs(preds_t - y_t)
        elif loss_func == "squared":
            losses = (preds_t - y_t) ** 2
        else:
            raise ValueError("loss_func must be 'absolute' or 'squared'")

        # Weight update rule
        weights *= np.exp(-eta * losses)
        weights /= np.sum(weights)  # normalize

    return pd.Series(predictions, index=df_predict_all.index, name="ewa_prediction"), weights_history


