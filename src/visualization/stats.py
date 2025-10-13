import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.graph_objs as go
import plotly.express as px
import numpy as np
import plotly.io as pio
pio.renderers.default = "browser"


def correlation_matrix(data, columns=None):
    """Compute the correlation matrix of the DataFrame."""
    assert columns is None or all(col in data.columns for col in columns), "Some columns are not in the DataFrame"
    assert isinstance(data, pd.DataFrame), "Input data must be a pandas DataFrame"
    if columns==None:
        return data.corr()
    else:
        return data[columns].corr()  

def heatmap(data, columns=None, title="Correlation Heatmap explanatory variables"):
    """Plot a heatmap of the correlation matrix."""
    assert columns is None or all(col in data.columns for col in columns), "Some columns are not in the DataFrame"
    assert isinstance(data, pd.DataFrame), "Input data must be a pandas DataFrame"
    if columns==None:
        corr = data.corr()
    else:
        corr = data[columns].corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True)
    plt.title(title)
    plt.show()

def residuals_vs_true_plot(y_true, y_pred, title="Residuals vs True Values", save=False, save_path=None):
    """
    Plots residuals against true values to assess prediction errors.
    If save=True, saves the figure to save_path.
    """
    # --- Convert to Series if needed ---
    if not isinstance(y_true, pd.Series):
        y_true = pd.Series(np.ravel(y_true), name="True Values")
    if not isinstance(y_pred, pd.Series):
        y_pred = pd.Series(np.ravel(y_pred), index=y_true.index, name="Predicted Values")

    # --- Calculate residuals ---
    residuals = y_true - y_pred

    # --- Create DataFrame for plotting ---
    df_residuals = pd.DataFrame({
        "True Values": y_true,
        "Residuals": residuals
    })

    # --- Plot ---
    fig = px.scatter(
        df_residuals,
        x="True Values",
        y="Residuals",
        title=title,
        labels={"True Values": "True Values", "Residuals": "Residuals"}
    )

    fig.add_hline(y=0, line_dash="dash", line_color="red")
    fig.update_layout(template="plotly_white", hovermode="closest")
    # --- Save if requested ---
    if save and save_path is not None:
        fig.write_html(save_path)
    fig.show()



def qqplot(y_true, y_pred, title="Q-Q Plot of Residuals", save=False, save_path=None):
    """
    Generates a Q-Q plot to assess if residuals follow a normal distribution.

    Parameters
    ----------
    y_true : array-like
        True target values.
    y_pred : array-like
        Predicted target values.
    title : str, optional
        Title of the plot.
    save : bool, optional
        Whether to save the plot as an image file.
    save_path : str, optional
        Path to save the image file if save is True.
    """

    import scipy.stats as stats

    # --- Convert to Series if needed ---
    if not isinstance(y_true, pd.Series):
        y_true = pd.Series(np.ravel(y_true), name="True Values")
    if not isinstance(y_pred, pd.Series):
        y_pred = pd.Series(np.ravel(y_pred), index=y_true.index, name="Predicted Values")

    # --- Calculate residuals ---
    residuals = y_true - y_pred

    # --- Q-Q Plot ---
    qq = stats.probplot(residuals, dist="norm", plot=None)
    theoretical_quantiles = qq[0][0]
    sample_quantiles = qq[0][1]

    df_qq = pd.DataFrame({
        "Theoretical Quantiles": theoretical_quantiles,
        "Sample Quantiles": sample_quantiles
    })

    fig = px.scatter(
        df_qq,
        x="Theoretical Quantiles",
        y="Sample Quantiles",
        title=title,
        labels={"Theoretical Quantiles": "Theoretical Quantiles", "Sample Quantiles": "Sample Quantiles"}
    )

    # Add 45-degree line
    min_val = min(df_qq.min())
    max_val = max(df_qq.max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        line=dict(color="red", dash="dash"),
        name="y=x"
    )) 

    # --- Save if requested ---
    if save and save_path is not None:
        fig.write_html(save_path)
    
    fig.show()
