import pandas as pd
import os, json

def load_data(file_path):
    if not file_path.endswith('.csv'):
        raise ValueError("Currently only CSV files are supported.")
    elif not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    else:
        data = pd.read_csv(file_path)
        return data
    

def load_best_params(tickers, models, base_path="result"):
    """
    Load best hyperparameters stored in JSON for each ticker and model.
    Returns: dict of dicts: best_params[ticker][model_class] = param_dict
    """
    best_params = {}

    for ticker in tickers:
        best_params[ticker] = {}
        for model_cls in models:
            model_name = model_cls.__name__
            param_file = os.path.join(base_path, ticker, model_name, "best_params.json")
            
            if os.path.exists(param_file):
                with open(param_file, "r") as f:
                    params = json.load(f)
                best_params[ticker][model_cls] = params
            else:
                # fallback: empty dict if no saved params (or LinearRegression without coefficients)
                best_params[ticker][model_cls] = {}
    return best_params
