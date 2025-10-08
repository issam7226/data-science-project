import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import io

st.set_page_config(page_title="📊 Data Analysis Platform", layout="wide")

# ===== TITLE =====
st.title("📊 Interactive Data Analysis & Reporting Platform")
st.markdown("Explore a dataset from built-in libraries, filter it, visualize, and download reports.")

# ===== SELECT DATASET =====
st.sidebar.header("📌 Dataset Selection")
dataset_name = st.sidebar.selectbox("Choose a dataset", ["tips", "iris", "penguins", "diamonds"])

@st.cache_data
def load_dataset(name):
    return sns.load_dataset(name)

df = load_dataset(dataset_name)

st.success(f"✅ Dataset '{dataset_name}' loaded successfully!")
st.write(f"**Shape:** {df.shape}")
st.dataframe(df.head())

# ===== SELECT COLUMNS =====
st.sidebar.header("📌 Column Selection & Filters")
cols = df.columns.tolist()
selected_cols = st.sidebar.multiselect("Select columns to display", cols, default=cols)

if selected_cols:
    df = df[selected_cols]
    st.write("### Selected Columns Preview")
    st.dataframe(df.head())

# ===== FILTER DATA =====
st.sidebar.subheader("Filter Data")
filter_col = st.sidebar.selectbox("Filter by column", selected_cols)
filter_val = st.sidebar.text_input(f"Value to filter '{filter_col}'")
if filter_val:
    df = df[df[filter_col].astype(str).str.contains(filter_val)]
    st.write(f"### Filtered Data ({len(df)} rows)")
    st.dataframe(df)

# ===== CHARTS =====
st.subheader("📈 Charts")
if len(selected_cols) >= 2:
    x_axis = st.selectbox("X-axis", selected_cols)
    y_axis = st.selectbox("Y-axis", selected_cols, index=1)
    color_col = st.selectbox("Color by", [None] + selected_cols)

    fig = px.scatter(df, x=x_axis, y=y_axis, color=color_col, title="Scatter Plot")
    st.plotly_chart(fig, use_container_width=True)

# ===== REPORT DOWNLOAD =====
st.subheader("📥 Download Report")

def convert_df_to_csv(df):
    return df.to_csv(index=False).encode("utf-8")

csv = convert_df_to_csv(df)

st.download_button(
    label="📥 Download Filtered CSV",
    data=csv,
    file_name=f"{dataset_name}_filtered.csv",
    mime="text/csv"
)

# ===== SUMMARY REPORT =====
st.subheader("📄 Generate Summary Report")
report = io.StringIO()
report.write("DATA SUMMARY REPORT\n")
report.write("===================\n")
report.write(f"Dataset: {dataset_name}\n")
report.write(f"Total rows: {df.shape[0]}\n")
report.write(f"Total columns: {df.shape[1]}\n")
report.write("\nCOLUMN INFO:\n")
report.write(str(df.describe(include="all")))
report_data = report.getvalue()

st.text(report_data)
st.download_button(
    label="📥 Download Summary Report",
    data=report_data,
    file_name=f"{dataset_name}_summary_report.txt",
    mime="text/plain"
)
