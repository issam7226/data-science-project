from sklearn.linear_model import LassoCV, LinearRegression
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import numpy as np

cac40_tickers = {
 "AIR.PA": "Airbus",
    "AI.PA": "Air Liquide",
    "ALO.PA": "Alstom",
    "MT.AS": "ArcelorMittal",
    "CS.PA": "AXA",
    "BNP.PA": "BNP Paribas",
    "CAP.PA": "Capgemini",
    "CA.PA": "Carrefour",
    "ACA.PA": "Crédit Agricole",
    "DG.PA": "Vinci",
    "ENGI.PA": "Engie",
    "EL.PA": "EssilorLuxottica",
    "RMS.PA": "Hermès",
    "KER.PA": "Kering",
    "OR.PA": "L'Oréal",
    "MC.PA": "LVMH",
    "ML.PA": "Michelin",
    "ORA.PA": "Orange",
    "PUB.PA": "Publicis",
    "RI.PA": "Pernod Ricard",
    "GLE.PA": "Société Générale",
    "SU.PA": "Schneider Electric",
    "SAN.PA": "Sanofi",
    "STLA.MI": "Stellantis",   # works better on Yahoo than STLA.PA
    "STM.PA": "STMicroelectronics",
    "TEC.PA": "Technip Energies",
    "HO.PA": "Thales",
    "URW.AS": "Unibail-Rodamco-Westfield",  # Amsterdam listing
    "WLN.PA": "Worldline",
    "AI.PA": "Air Liquide",
    "BN.PA": "Danone",
    "LR.PA": "Legrand",
    "DG.PA": "Vinci",
    "UL.PA": "Unilever",
    "SGO.PA": "Saint-Gobain",
    "CA.PA": "Carrefour",
}

macro_tickers = {
    "^FCHI": "CAC40_Index",
    "CL=F": "Oil_WTI",
    "BZ=F": "Oil_Brent",
    "GC=F": "Gold",
    "ALI=F": "Aluminium",
    "CT=F": "Cotton"   # textile proxy
}

bond_tickers = {
    "DE10Y.BE": "Germany_10Y",
    "FR10Y.BE": "France_10Y"
}

DEFAULT_START = "2015-01-02"
DEFAULT_END = "2025-01-01"


target_variable = ['Airbus',
'Air Liquide',
'Alstom',
'ArcelorMittal',
'AXA',
'BNP Paribas',
'Capgemini',
'Carrefour',
'Crédit Agricole',
'Vinci',
'Engie',
'EssilorLuxottica',
'Hermès',
'Kering',
"L'Oréal",
'LVMH',
'Michelin',
'Orange',
'Publicis',
'Pernod Ricard',
'Société Générale',
'Schneider Electric',
'Sanofi',
'Stellantis',
'STMicroelectronics',
'Technip Energies',
'Thales',
'Unibail-Rodamco-Westfield',
'Worldline',
'Danone',
'Legrand',
'Unilever',
'Saint-Gobain',
'CAC40_Index']


explanatory_variables = ['Oil_WTI',
'Oil_Brent',
'Gold',
'Aluminium',
'Cotton']

hyperparam_grid_forall_instance = {
    RandomForestRegressor: {
        "n_estimators": [100, 200, 500, 1000],
        "max_depth": [None, 5, 10, 20, 50],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": np.arange(1, 1000),
        "bootstrap": [True, False]
    },
    XGBRegressor: {
        "n_estimators": [100, 200, 500, 1000],
        "max_depth": [3, 5, 7, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "gamma": [0, 0.1, 0.3, 0.5],
        "min_child_weight": [1, 3, 5],
        "reg_alpha": [0, 0.01, 0.1, 1],
        "reg_lambda": [1, 1.5, 2, 3]
    },
    LassoCV: {
        "eps": np.linspace(1e-2, 1e-7, 1000),
        "alphas": np.arange(50, 10000),
        "cv": [3, 5, 7, 10],
        "max_iter": [1000, 5000, 10000],
        "tol": [1e-3, 1e-4, 1e-5],
        "fit_intercept": [True, False],
        "positive": [False, True]
    },
    Prophet: {
        "changepoint_prior_scale": np.logspace(0.001, 0.5),
        "seasonality_mode": ['multiplicative', "additive"],
        "seasonality_prior_scale": np.logspace(0.01, 10)
    },
    LinearRegression: {}  # No hyperparameters for LinearRegression
}