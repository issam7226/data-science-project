import numpy as np
import pandas as pd
from sklearn.utils import resample
import plotly.express as px


# ===============================================================
# 1. CORE STRESS TEST FUNCTION
# ===============================================================
def stress_test_timeseries(model, X, y, stress_scenarios, predict_func, freq='M'):
    """
    Apply multiple stress scenarios to test model robustness on time series data.

    Parameters
    ----------
    model : trained model
        The fitted model object.
    X, y : pandas DataFrame or Series
        Original features and target (daily frequency).
    stress_scenarios : dict[str, callable]
        Dictionary of stress scenarios, each a function (X, y) -> (X_stressed, y_stressed)
    predict_func : callable
        A function that takes (model, X_stressed) and returns predictions aggregated per month.
    freq : str
        Frequency for aggregation ('M' by default for monthly).

    Returns
    -------
    pandas.DataFrame
        Combined results across all scenarios.
    """
    results = []
    for name, scenario_func in stress_scenarios.items():
        Xs, ys = scenario_func(X.copy(), y.copy())
        y_pred = predict_func(model, Xs)

        result = pd.DataFrame({
            'y_true': ys.resample(freq).mean(),
            'y_pred': y_pred,
        })
        result['scenario'] = name
        results.append(result)

    return pd.concat(results)


# ===============================================================
# 2. STRESS SCENARIOS
# ===============================================================
def stress_volatility(X, y, factor=2.0):
    """Simulate volatility doubling."""
    noise = np.random.normal(0, y.std() * (factor - 1), size=len(y))
    y_stressed = y + noise
    return X, y_stressed


def stress_drop(X, y, drop_percent=-0.2, duration=20):
    """Simulate a sharp market drop over N days."""
    y_stressed = y.copy()
    start = np.random.randint(0, len(y) - duration)
    y_stressed.iloc[start:start+duration] *= (1 + drop_percent)
    return X, y_stressed


def stress_regime_shift(X, y, shift_factor=1.5):
    """Simulate a permanent change in mean level."""
    split = np.random.randint(int(0.4*len(y)), int(0.6*len(y)))
    y_stressed = y.copy()
    y_stressed.iloc[split:] *= shift_factor
    return X, y_stressed


def stress_noise(X, y, noise_level=0.05):
    """Add random noise (e.g., data uncertainty)."""
    y_stressed = y * (1 + np.random.normal(0, noise_level, size=len(y)))
    return X, y_stressed


def stress_bootstrap_extremes(X, y, block_size=30, n_blocks=12, stress_factor=2.5):
    """Resample monthly blocks and inject extreme tails."""
    y_blocks = [y[i:i+block_size] for i in range(0, len(y), block_size)]
    y_boot = pd.concat(resample(y_blocks, replace=True, n_samples=n_blocks))
    # amplify extremes
    q_low, q_high = y_boot.quantile([0.05, 0.95])
    y_stressed = y_boot.copy()
    y_stressed[y_stressed < q_low] *= stress_factor
    y_stressed[y_stressed > q_high] /= stress_factor
    return X.loc[y_stressed.index], y_stressed


# ===============================================================
# 3. AGGREGATION AND PREDICTION FUNCTION
# ===============================================================
def predict_monthly(model, X_daily):
    """
    Example of monthly prediction function for models trained on daily data.
    Adjust if you have your own function.
    """
    y_pred_daily = model.predict(X_daily)
    y_pred_series = pd.Series(y_pred_daily, index=X_daily.index)
    return y_pred_series.resample('M').mean()


# ===============================================================
# 4. VISUALIZATION FUNCTION
# ===============================================================
def plot_stress_results(results):
    """
    Plot model robustness across stress scenarios using Plotly.
    """
    df = results.reset_index().rename(columns={'index': 'date'})
    fig = px.line(
        df,
        x='date',
        y=['y_true', 'y_pred'],
        color='scenario',
        facet_row='scenario',
        title='Model Robustness under Stress Scenarios'
    )
    fig.update_layout(height=800, showlegend=True)
    fig.show()


# ===============================================================
# 5. EXAMPLE USAGE (you can comment this out in production)
# ===============================================================
if __name__ == "__main__":
    from sklearn.linear_model import LinearRegression

    # --- Synthetic daily time series example ---
    dates = pd.date_range(start="2020-01-01", periods=500, freq="D")
    y = pd.Series(np.sin(np.linspace(0, 20, 500)) + np.random.normal(0, 0.1, 500), index=dates)
    X = pd.DataFrame({'t': np.arange(len(y))}, index=dates)

    # --- Train a simple model ---
    model = LinearRegression().fit(X, y)

    # --- Define scenarios ---
    stress_scenarios = {
        "volatility_spike": lambda X, y: stress_volatility(X, y, factor=2.5),
        "market_crash": lambda X, y: stress_drop(X, y, drop_percent=-0.3),
        "regime_shift": lambda X, y: stress_regime_shift(X, y, shift_factor=1.3),
        "data_uncertainty": lambda X, y: stress_noise(X, y, noise_level=0.1),
        "bootstrap_extremes": lambda X, y: stress_bootstrap_extremes(X, y),
    }

    # --- Run stress test ---
    results_stress = stress_test_timeseries(
        model=model,
        X=X,
        y=y,
        stress_scenarios=stress_scenarios,
        predict_func=predict_monthly,
    )

    # --- Plot ---
    plot_stress_results(results_stress)
