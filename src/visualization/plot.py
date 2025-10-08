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

# Example usage:
# df = pd.read_csv("your_dataset.csv")
# plot_all_columns(df)

import pandas as pd
import plotly.express as px
import numpy as np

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