import os
import plotly.express as px
import pandas as pd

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


