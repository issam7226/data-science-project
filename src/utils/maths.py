import numpy as np

def score(y_true, y_pred):
    """
    Compute RMSE and MAPE between true and predicted values.

    Parameters
    ----------
    y_true : array-like
        True target values.
    y_pred : array-like
        Predicted target values.

    Returns
    -------
    dict
        Dictionary with 'RMSE', 'MAE' and 'MAPE' scores.
    """
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    mae = np.mean(np.abs(y_true - y_pred))
    print(f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%")
    return {"RMSE": rmse, "MAE": mae,"MAPE": mape}