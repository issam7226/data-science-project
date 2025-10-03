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

    fig.update_layout(template="plotly_white", hovermode="x unified")
    fig.show()
