import os
import plotly.express as px
import pandas as pd
import plotly.graph_objs as go

def plot_all_columns(df: pd.DataFrame, output_dir="./result/plot_variable"):
    """
    Plots all numeric columns in the dataframe and saves them as HTML files.

    Args:
        df (pd.DataFrame): Input dataset.
        output_dir (str): Folder to save plots. Default: "./result/plot_variable".
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            fig = px.line(df, y=col, title=f"{col} over index")
            fig.write_html(f"{output_dir}/{col}.html")
            print(f"Saved plot for {col} -> {output_dir}/{col}.html")



def plot_ols_time_series(y_train, y_test, y_pred, title="OLS Regression Fit and Predictions"):
    """
    Plots training data, test actual data, and OLS predictions in a time series plot using Plotly.

    Parameters:
    -----------
    y_train : pandas Series
        Training target values with datetime index
    y_test : pandas Series
        Test target values with datetime index
    y_pred : array-like
        Predictions corresponding to y_test
    title : str
        Title of the plot
    """

    # --- Assertions ---
    assert isinstance(y_train.index, pd.DatetimeIndex), "y_train index must be a datetime index"
    assert isinstance(y_test.index, pd.DatetimeIndex), "y_test index must be a datetime index"
    assert len(y_test) == len(y_pred), "y_test and y_pred must have the same length"

    y_train = y_train.squeeze()
    y_test = y_test.squeeze()
    y_pred = pd.Series(np.ravel(y_pred), index=y_test.index)

    # Create DataFrames for each series
    df_train = pd.DataFrame({
        "Index": y_train.index,
        "Value": y_train.to_numpy(),
        "Series": "Training Data"
    })

    df_test = pd.DataFrame({
        "Index": y_test.index,
        "Value": y_test.to_numpy(),
        "Series": "Test Actual"
    })

    df_pred = pd.DataFrame({
        "Index": y_test.index,
        "Value": y_pred,
        "Series": "Test Predicted (OLS)"
    })

    # Combine all
    df_all = pd.concat([df_train, df_test, df_pred], axis=0)

    # Plot
    fig = px.line(
        df_all,
        x="Index",
        y="Value",
        color="Series",
        title=title,
        labels={"Index": "Time", "Value": "Value"}
    )
    fig.update_yaxes(range=[0, 70])
    fig.update_layout(template="plotly_white", hovermode="x unified")
    fig.show()


import pandas as pd
import numpy as np
import plotly.express as px

def plot_multi_predictions(y_train, y_test, y_pred_df, title="Model Predictions vs Actuals"):
    """
    Plot training data, test data, and multiple model predictions on the same plot.

    Parameters
    ----------
    y_train : pandas Series
        Training target values (any index type)
    y_test : pandas Series
        Test target values (any index type)
    y_pred_df : pandas DataFrame or Series
        Predicted values for the test set.
        - If DataFrame: each column corresponds to a model (e.g., y_pred_Lasso, y_pred_RF, ...)
        - If Series: treated as a single prediction
    title : str, optional
        Title of the plot
    """

    # --- Ensure y_pred_df is DataFrame ---
    if isinstance(y_pred_df, pd.Series):
        y_pred_df = y_pred_df.to_frame(name="Prediction")

    # Align lengths
    assert len(y_test) == len(y_pred_df), "y_test and y_pred_df must have the same length"

    # --- Base DataFrames ---
    df_train = pd.DataFrame({
        "Index": y_train.index,
        "Value": y_train.values.ravel(),
        "Series": "Training Data"
    })

    df_test = pd.DataFrame({
        "Index": y_test.index,
        "Value": y_test.values.ravel(),
        "Series": "Test Actual"
    })

    # --- Predictions ---
    df_preds = y_pred_df.copy()
    df_preds["Index"] = df_test["Index"].values
    df_preds = df_preds.melt(id_vars="Index", var_name="Series", value_name="Value")

    # --- Combine all ---
    df_all = pd.concat([df_train, df_test, df_preds], axis=0)

    # --- Plot ---
    fig = px.line(
        df_all,
        x="Index",
        y="Value",
        color="Series",
        title=title,
        labels={"Index": "Observation", "Value": "Target / Prediction"}
    )

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        legend_title_text="Legend",
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02
        )
    )

    fig.show()

def residuals_vs_true_plot(y_true, y_pred, title="Residuals vs True Values"):
    """
    Plots residuals against true values to assess prediction errors.

    Parameters
    ----------
    y_true : array-like
        True target values.
    y_pred : array-like
        Predicted target values.
    title : str, optional
        Title of the plot.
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
    fig.show()

def qqplot(y_true, y_pred, title="Q-Q Plot of Residuals"):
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

