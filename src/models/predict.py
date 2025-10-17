import pandas as pd
import numpy as np
import os
from utils.paths import PROJECT_ROOT
from prophet import Prophet  # Prophet import correct
from models.search_param import hyperparameters_searchs, prophet_grid_search
from sklearn.linear_model import LinearRegression
import json
import joblib
import pickle
from filelock import FileLock

def expanding_monthly_forecast(model, X_train, y_train, X_test, y_test, param={}):
    preds = []
    X_hist, y_hist = X_train.copy(), y_train.copy()

    if isinstance(y_test.index, pd.RangeIndex):
        y_test.index = pd.date_range(start=y_test.index[0], periods=len(y_test), freq='B')

    test_months = sorted(set((d.year, d.month) for d in y_test.index))
    name_target = y_test.columns[0] if isinstance(y_test, pd.DataFrame) else y_test.name
    result_path = os.path.join(PROJECT_ROOT, "result", name_target, model.__name__)
    os.makedirs(result_path, exist_ok=True)

    lock_path = os.path.join(result_path, ".lock")
    lock = FileLock(lock_path)

    print(f"🚀 Running expanding monthly forecast for {model.__name__} on target '{name_target}'")

    with lock:  # 🔒 Empêche plusieurs écritures simultanées
        if not os.path.exists(os.path.join(result_path, "prediction_results.csv")):
            for i, (year, month) in enumerate(test_months):
                mask_month = (y_test.index.year == year) & (y_test.index.month == month)
                y_curr = y_test.loc[mask_month]
                if y_curr.empty:
                    continue

                month_str = f"{year}-{month:02d}"
                model_file = os.path.join(result_path, "trained_model", f"model_{month_str}.pkl")
                os.makedirs(os.path.dirname(model_file), exist_ok=True)

                print(f"🔁 Training for {month_str}...")

                X_curr = X_test.loc[mask_month]
                X_hist = pd.concat([X_hist, X_curr])
                y_hist = pd.concat([y_hist, y_curr])

                # === Train ===
                if model == Prophet:
                    df_hist = pd.DataFrame({"ds": y_hist.index, "y": y_hist.values.ravel()})
                    model_ = model(**param)
                    model_.fit(df_hist)
                    df_future = pd.DataFrame({"ds": y_curr.index})
                    forecast = model_.predict(df_future)
                    y_pred = forecast["yhat"].values
                else:
                    model_ = model(**param)
                    model_.fit(X_hist, np.ravel(y_hist))
                    y_pred = model_.predict(X_curr).ravel()

                y_pred_series = pd.Series(y_pred, index=y_curr.index, name=model.__name__)

                # === Safe save ===
                joblib.dump(model_, model_file)
                preds.append(y_pred_series)

            y_pred_series = pd.concat(preds).sort_index()
            y_pred_series = y_pred_series.reindex(y_test.index)
            full_pred_path = os.path.join(result_path, "prediction_results.csv")
            full_df = pd.DataFrame({"ds": y_pred_series.index, model.__name__: y_pred_series.values})
            full_df.to_csv(full_pred_path, index=False)
            print(f"✅ Forecast complete. Results saved in {result_path}")
        else:
            print(f"✅ Forecast already exists. Loading from {result_path}")
            y_pred_series = pd.read_csv(os.path.join(result_path, "prediction_results.csv"))
            if "ds" in y_pred_series.columns:
                y_pred_series.set_index("ds", inplace=True)
            y_pred_series.index = pd.to_datetime(y_pred_series.index)
            y_pred_series.name = model.__name__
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
        
        y_t = y_true.iloc[t]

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




def search_fit_predict(model, X_train, y_train, X_test, y_test, param_grid={}):
    """
    Searches for best hyperparameters, fits the model, and predicts on test set.
    Runs expanding monthly forecast if one of the output files (CSV or PKL) is missing.
    """

    print(f"\n🔍 Starting search, fit, and predict for model {model.__name__} and stocks of {y_train.name}")

    # === Define result path ===
    result_path = os.path.join(PROJECT_ROOT, "result", y_train.name, model.__name__)
    os.makedirs(result_path, exist_ok=True)

    csv_path = os.path.join(result_path, "prediction_results.csv")
    pkl_path = os.path.join(result_path,"model_trained", "trained_model.pkl")
    param_path = os.path.join(result_path, "best_params.json")

    # === Load or compute best_params ===
    if os.path.exists(param_path):
        with open(param_path, "r") as f:
            best_params = json.load(f)
        print(f"📦 Loaded pre-saved best_params for {model.__name__}: {best_params}")

    elif model == LinearRegression:
        best_params = {}

    elif model == Prophet:
        print(f"🔍 Performing hyperparameter search for {model.__name__}...")
        best_params = prophet_grid_search(
            y_train, param_grid, n_iter=150, n_splits=5, scoring="rmse", verbose=1
        )
        with open(param_path, "w") as f:
            json.dump(best_params, f, indent=4)

    else:
        print(f"🔍 Performing hyperparameter search for {model.__name__}...")
        best_params = hyperparameters_searchs(
            model=model,
            grid=param_grid,
            X_train=X_train,
            y_train=y_train,
            n_iter=50
        )
        with open(param_path, "w") as f:
            json.dump(best_params, f, indent=4)

    # === Condition: Run forecasting if any required file is missing ===
    pkl_exists = os.path.exists(pkl_path)

    if pkl_exists:
        print(f"✅ PKL found — loading pre-saved results for {model.__name__}.")
        y_pred = pd.read_csv(csv_path)
        if "ds" in y_pred.columns:
            y_pred.set_index("ds", inplace=True)
        if model.__name__ not in y_pred.columns:
            y_pred.columns = [model.__name__]

    else:
        print(f"⚙️ Missing at least one file (PKL={pkl_exists}) — running forecasting...")
        y_pred = expanding_monthly_forecast(model, X_train, y_train, X_test, y_test, best_params)

        # Save trained model globally (optional, for reuse)
        if not pkl_exists:
            print(f"💾 Saving global trained model for {model.__name__}...")
            with open(pkl_path, "wb") as f:
                pickle.dump(model, f)

    # === Ensure output format ===
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.to_frame()

    print(f"🏁 Done with {model.__name__} for target {y_train.name}\n")
    return model, y_pred, best_params

if __name__ == "__main__":
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from utils.paths import PROJECT_ROOT
    from utils.paths import PROCESSED_DATA
    from data.data_preprocessing import datetime_indexation
    from models.predict import expanding_monthly_forecast
    from models.search_param import hyperparameters_searchs
    import json
    from utils.maths import score
    import numpy as np
    import os

    X_test = datetime_indexation(pd.read_csv(os.path.join(PROCESSED_DATA, "X_test_processed.csv")))
    X_train = datetime_indexation(pd.read_csv(os.path.join(PROCESSED_DATA, "X_train_processed.csv")))
    y_test = datetime_indexation(pd.read_csv(os.path.join(PROCESSED_DATA, "y_test.csv")))
    y_train = datetime_indexation(pd.read_csv(os.path.join(PROCESSED_DATA, "y_train.csv")))
    X_train.head()

    print(search_fit_predict(RandomForestRegressor, X_train, y_train, X_test, y_test))