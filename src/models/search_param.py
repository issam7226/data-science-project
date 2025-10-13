from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
import json
import pandas as pd
import os 
import numpy as np
from utils.paths import PROJECT_ROOT
import time
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

def hyperparameters_searchs(model, grid, X_train, y_train, n_splits=5, n_iter=20, scoring="neg_root_mean_squared_error", random_state=42, verbose=1):
    """
    Performs a time-series-aware randomized hyperparameter search using TimeSeriesSplit.

    Parameters
    ----------
    model : object
        Must implement .fit(X, y) and .predict(X)
    grid : dict
        Dict of hyperparameters to sample from
    X_train : pd.DataFrame
        Training features with DateTimeIndex
    y_train : pd.Series
        Training target with DateTimeIndex
    n_splits : int, optional
        Number of splits for TimeSeriesSplit, by default 5
    n_iter : int, optional
        Number of random combinations to try, by default 20
    scoring : str or callable, optional
        Scoring metric, by default "neg_root_mean_squared_error"
    random_state : int, optional
        Random seed for reproducibility, by default 42
    verbose : int, optional
        Verbosity level for search, by default 1

    Returns
    -------
    dict
        Best hyperparameters found
    """

    assert isinstance(X_train, (pd.DataFrame, np.ndarray)), "X_train must be a DataFrame or ndarray"
    assert isinstance(y_train, pd.Series), "y_train must be a pandas Series"
    assert len(X_train) == len(y_train), "X_train and y_train must have the same length"
    assert isinstance(y_train.index, pd.DatetimeIndex), "y_train index must be a DateTimeIndex"
    # Ensure chronological order
    if type(X_train) is pd.DataFrame:
        X_train = X_train.sort_index()
    else:
        X_train = pd.DataFrame(X_train, index=y_train.index).sort_index()

    y_train = y_train.sort_index()
    # Define a time series split
    tscv = TimeSeriesSplit(n_splits=n_splits)

    t1 = time.time()
    # Define randomized search
    search = RandomizedSearchCV(
        estimator=model(),
        param_distributions=grid,
        n_iter=n_iter,
        scoring=scoring,
        cv=tscv,
        n_jobs=-1,
        random_state=random_state,
        verbose=verbose, error_score='raise'
    )

    t2 = time.time()
    print(f"\n⏱️ TimeSeriesSplit and RandomizedSearchCV setup took {t2 - t1:.2f} seconds.")

    # Fit search
    search.fit(X_train, y_train)

    # ✅ Define result folder
    result_path = os.path.join(PROJECT_ROOT, "result", y_train.name,model.__name__)
    os.makedirs(result_path, exist_ok=True)

    # ✅ Save results
    results_df = pd.DataFrame(search.cv_results_)
    results_df.to_csv(os.path.join(result_path, "cv_results.csv"), index=True)

    # Convert numpy types to native Python types
    best_params_clean = {k: (v.item() if isinstance(v, (np.integer, np.floating)) else v)
                     for k, v in search.best_params_.items()}

    with open(os.path.join(result_path, "best_params.json"), "w") as f:
        json.dump(best_params_clean, f, indent=4)   

    print(f"Best score ({scoring}): {search.best_score_:.4f}")
    print("Best parameters found:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")


    return search.best_params_



def prophet_grid_search(y_train, grid, n_iter=150, n_splits=5, scoring="rmse", verbose=1):
    """
    Manual hyperparameter search for Prophet models using expanding time-series cross-validation.

    Parameters
    ----------
    y_train : pd.Series
        Training target with DateTimeIndex
    grid : dict
        Dictionary of Prophet hyperparameters to test, e.g.
        {"changepoint_prior_scale": [0.01, 0.1], "seasonality_prior_scale": [1.0, 10.0]}
    n_splits : int
        Number of expanding windows to evaluate
    scoring : str
        "rmse" or "mape"
    verbose : int
        Verbosity level

    Returns
    -------
    dict
        Best hyperparameters found
    """


    dates = y_train.index
    n = len(dates)

    # Define expanding windows
    split_indices = np.linspace(int(n / (n_splits + 1)), n, n_splits + 1, dtype=int)[1:]

    # ✅ Tirage aléatoire des combinaisons
    param_combinations = []
    keys = list(grid.keys())
    for _ in range(n_iter):
        combo = {k: np.random.choice(grid[k]) for k in keys}
        param_combinations.append(combo)


    results = []

    if verbose:
        print(f"⏱️ Testing {len(param_combinations)} Prophet configurations over {n_splits} folds...")

    t1 = time.time()

    for i, params in enumerate(param_combinations, 1):
        scores = []

        for split in range(n_splits - 1):
            train_idx = dates[:split_indices[split]]
            val_idx = dates[split_indices[split]:split_indices[split + 1]]

            y_train_split = y_train.loc[train_idx]
            y_val_split = y_train.loc[val_idx]

            df_train = pd.DataFrame({"ds": y_train_split.index, "y": y_train_split.values.ravel()})
            df_future = pd.DataFrame({"ds": y_val_split.index})

            model = Prophet(**params)
            model.fit(df_train)

            forecast = model.predict(df_future)
            y_pred = forecast["yhat"].values

            if scoring == "rmse":
                score = mean_squared_error(y_val_split, y_pred)
            elif scoring == "mape":
                score = mean_absolute_percentage_error(y_val_split, y_pred)
            else:
                raise ValueError("scoring must be 'rmse' or 'mape'")

            scores.append(score)

        mean_score = np.mean(scores)
        results.append({**params, scoring: mean_score})

        if verbose:
            print(f"[{i}/{len(param_combinations)}] Params={params} → {scoring.upper()}={mean_score:.4f}")

    t2 = time.time()
    
    print(f"\n⏱️ Prophet grid search completed in {t2 - t1:.2f} seconds.")
    # Sort by score (ascending = better)
    results_df = pd.DataFrame(results).sort_values(by=scoring).reset_index(drop=True)
    best_params = results_df.iloc[0].drop(columns=[scoring]).to_dict()
    # Remove any non-hyperparameter keys if present
    best_params.pop("rmse", None)

    # === Save results ===
    result_path = os.path.join(PROJECT_ROOT, "result", y_train.name,"Prophet")
    os.makedirs(result_path, exist_ok=True)

    results_df.to_csv(os.path.join(result_path, "cv_results.csv"), index=False)
    with open(os.path.join(result_path, "best_params.json"), "w") as f:
        json.dump(best_params, f, indent=4)

    if verbose:
        print("\n✅ Best parameters found:")
        print(json.dumps(best_params, indent=4))
        print(f"→ Best mean {scoring.upper()}: {results_df.iloc[0][scoring]:.4f}")

    return best_params

