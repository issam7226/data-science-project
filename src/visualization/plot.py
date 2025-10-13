import os
import plotly.express as px
import pandas as pd
import plotly.graph_objs as go
import streamlit as st
import numpy as np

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



def plot_model_predictions(y_true, y_test_index, y_pred_test, title="Model Fit and Test Predictions", show=True):
    """
    Plots one unique true series (train + test) and model predictions on the test period.

    Parameters
    ----------
    y_true : pandas Series
        Full true target values (train + test) with a datetime index.
    y_test_index : pandas Index
        Datetime index corresponding to the test period.
    y_pred_test : array-like or pandas Series
        Model predictions for the test period (aligned with y_test_index).
    title : str
        Title of the plot.
    show : bool
        If True, displays the plot in Streamlit. Otherwise returns the Plotly figure.
    """

    # --- Assertions ---
    assert isinstance(y_true.index, pd.DatetimeIndex), "y_true must have a DatetimeIndex"
    assert all(idx in y_true.index for idx in y_test_index), "y_test_index must be subset of y_true.index"

    # --- Prepare predictions ---
    y_pred_test = pd.Series(
        np.ravel(y_pred_test),
        index=y_test_index,
        name="Predictions (Test)"
    )

    # --- Create DataFrames ---
    df_true = pd.DataFrame({
        "Index": y_true.index,
        "Value": y_true.values,
        "Series": "True Values"
    })

    df_pred = pd.DataFrame({
        "Index": y_pred_test.index,
        "Value": y_pred_test.values,
        "Series": "Predictions (Test)"
    })

    # --- Combine ---
    df_all = pd.concat([df_true, df_pred], axis=0)

    # --- Plot ---
    fig = px.line(
        df_all,
        x="Index",
        y="Value",
        color="Series",
        title=title,
        labels={"Index": "Date", "Value": "Target / Prediction"}
    )

    # --- Styling ---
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

    # --- Show or return ---
    if show:
        st.plotly_chart(fig, use_container_width=True)
    else:
        return fig


import pandas as pd
import plotly.express as px
import streamlit as st

def plot_multi_predictions(y_true, y_test_pred, title=None, show=True):
    """
    Plot y_true (train + test) and y_pred_test (only test) on the same timeline.

    Parameters
    ----------
    y_true : pandas Series
        True full target values (with datetime index).
    y_test_pred : pandas Series or DataFrame
        Predictions for the test period (must have datetime index matching test period).
    title : str, optional
        Plot title.
    show : bool, optional
        Whether to display in Streamlit or return fig.
    """

    # Ensure Series or DataFrame format
    if isinstance(y_test_pred, pd.Series):
        y_test_pred = y_test_pred.to_frame(name="Predicted")

    # --- True values ---
    df_true = pd.DataFrame({
        "Index": y_true.index,
        "Value": y_true.values,
        "Series": "True Values"
    })

    # --- Predictions ---
    df_preds = y_test_pred.copy()
    df_preds["Index"] = df_preds.index
    df_preds = df_preds.melt(id_vars="Index", var_name="Series", value_name="Value")

    # --- Combine all ---
    df_all = pd.concat([df_true, df_preds], axis=0)

    # Default title
    if title is None:
        title = f"Predictions vs True Values: {y_true.name or 'Target'}"

    # --- Plot ---
    fig = px.line(
        df_all,
        x="Index",
        y="Value",
        color="Series",
        title=title,
        labels={"Index": "Time", "Value": "Target / Prediction"}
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

    # --- Output ---
    if show:
        st.plotly_chart(fig, use_container_width=True)
    else:
        return fig
