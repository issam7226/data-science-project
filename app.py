import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import numpy as np
from utils.paths import PROJECT_ROOT
from visualization.plot import plot_multi_predictions
from utils.paths import PROCESSED_DATA
from data.data_preprocessing import datetime_indexation
from src.prediction_Bnp_CA import run_main


@st.cache_resource
def load_main_results():
    return run_main()

y, df_dict = load_main_results()

# ====== PAGE CONFIG ======
st.set_page_config(
    page_title="Study of BNP & Crédit Agricole Stocks",
    layout="wide"
)

# ====== FRONT PAGE ======
def front_page():
    st.markdown(
        """
        <style>
        .main-bg {
            background-image: url('...');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            width: 100vw;
            height: 100vh;
            z-index: -1;
        }
        </style>
        <div class="main-bg"></div>
        """,
        unsafe_allow_html=True
    )
    st.markdown(
        "<div style='text-align:center;color:white'><h1>Study of BNP & Crédit Agricole Stocks</h1></div>",
        unsafe_allow_html=True
    )



def navigation_links(selected_page):
    st.sidebar.header("Navigate")
    return st.sidebar.radio("Go to", list(PAGES.keys()), index=list(PAGES.keys()).index(selected_page))


# ====== CACHED DATA LOADING ======
@st.cache_data
def load_predictions(company):
    """Load precomputed predictions for a given company and model."""
    path = f"/Users/issamfakir/Documents/data-science-project/result/{company}/all_predictions.csv"
    df = pd.read_csv(path)
    return df


# ====== PLOT FUNCTIONS ======
def plot_predictions(df, company, model):
    plot_multi_predictions(df[company],df_dict[company][[model]])

def plot_residuals(df, company, model):
    df["Residuals"] = df["True"] - df["Predicted"]
    fig = px.histogram(df, x="Residuals", nbins=40,
                       title=f"Residuals Distribution - {model} ({company})")
    st.plotly_chart(fig, use_container_width=True)

def plot_qq(df, company, model):
    residuals = df["True"] - df["Predicted"]
    qq_fig = ff.create_qqplot(residuals, line='s', title=f"QQ Plot - {model} ({company})")
    st.plotly_chart(qq_fig, use_container_width=True)


# ====== ML TIME SERIES PAGE ======
def ml_timeseries_page():
    st.header("🤖 ML for Time Series")
    st.markdown("### Explore model predictions for BNP Paribas and Crédit Agricole")

    st.sidebar.header("Filters")
    company_choice = st.sidebar.radio(
        "Select Company",
        ["General predictions", "BNP Paribas", "Crédit Agricole"]
    )

    if company_choice == "General predictions":
        st.subheader("📊 General Predictions Overview")
        # Load and display general overview plots for both companies
        for company in ["BNP Paribas", "Crédit Agricole"]:
            st.markdown(f"### {company}")
            general_df = df_dict[company]
            plot_multi_predictions(y[company], general_df, True)
    else:
        # Show model selector only for specific companies
        model_choice = st.sidebar.selectbox(
            f"Select Model for {company_choice}",
            df_dict["BNP Paribas"].columns
        )

        st.subheader(f"{model_choice} Results for {company_choice}")

        # Display plots
        col1, col2 = st.columns(2)
        with col1:
            plot_predictions(y, company_choice,model_choice)
        with col2:
            plot_residuals(y, company_choice, model_choice)



# ====== OTHER PAGES ======
def greeks_page():
    st.header("📈 Greeks")
    st.info("This page will display option Greeks (Delta, Gamma, Vega, Theta, Rho) for BNP and Crédit Agricole stocks.")

def monte_carlo_page():
    st.header("🎲 Monte Carlo Portfolio Simulation")
    st.info("This page will simulate portfolio returns using Monte Carlo methods.")

def var_page():
    st.header("📉 Value at Risk (VaR)")
    st.info("This page will estimate VaR for BNP and Crédit Agricole portfolios.")

def risk_analysis_page():
    st.header("⚠️ Risk Analysis")
    st.info("This page will provide risk metrics and stress tests for the stocks and portfolios.")


## ====== PAGE ROUTER ======
PAGES = {
    "Front Page": front_page,
    "Greeks": greeks_page,
    "ML for Time Series": ml_timeseries_page,
    "Monte Carlo Portfolio": monte_carlo_page,
    "VaR": var_page,
    "Risk Analysis": risk_analysis_page
}

# ✅ Persist selected page across reruns
def navigation_links():
    st.sidebar.header("Navigate")
    return st.sidebar.radio("Go to", list(PAGES.keys()))

# ✅ Store page selection in session_state
if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Front Page"

st.session_state.selected_page = navigation_links()

# 🧠 Sanity check — this should *not* switch back to Front Page automatically anymore
st.write("Current page:", st.session_state.selected_page)

# Render selected page
PAGES[st.session_state.selected_page]()
