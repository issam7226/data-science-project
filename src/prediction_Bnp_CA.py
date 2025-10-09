import os, json
import pandas as pd
from sklearn.pipeline import Pipeline
from data import make_dataset
from utils.config import explanatory_variables
from utils.paths import RAW_DATA
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler 
from sklearn.impute import SimpleImputer
from data.data_preprocessing import AddDeterministicVariables
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from visualization.plot import plot_all_columns, plot_multi_predictions
from data.data_preprocessing import datetime_indexation
from sklearn.linear_model import LassoCV, LinearRegression
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from utils.paths import PROJECT_ROOT
from models.predict import EWA
from models.predict import search_fit_predict
from utils.config import hyperparam_grid_forall_instance as param_grid

raw_dataset_path = RAW_DATA + "/full_cac40_macro_dataset.csv"

    # 1. Make / refresh raw dataset
if os.path.exists(raw_dataset_path):
    print(f"📂 Found existing dataset at {raw_dataset_path}. Loading it...")
    raw_df = pd.read_csv(raw_dataset_path, index_col=0, parse_dates=True).dropna(axis=1,how="all")
else:
    print("📥 No dataset found. Downloading from yfinance...")
    raw_df = make_dataset.build_full_dataset()
    raw_df.to_csv(raw_dataset_path)
    print(f"✅ Raw dataset saved to {raw_dataset_path}")

X = np.log(raw_df[explanatory_variables])
y = raw_df[["BNP Paribas","Crédit Agricole"]]  

# Chronological split index
split_idx = int(len(raw_df) * 0.7)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

X_train = datetime_indexation(X_train, datetime_index=False)
y_train = datetime_indexation(y_train, datetime_index=False)

X_test = datetime_indexation(X_test, datetime_index=False)
y_test = datetime_indexation(y_test, datetime_index=False)

print("Train size:", X_train.shape, y_train.shape)
print("Test size:", X_test.shape, y_test.shape)
print("Number of Nan value for explanatory variable before preprocessing is:", X.isna().sum().sum(),"\n")

# PREPROCESSING TARGET VARIABLES
scaler = MinMaxScaler().set_output(transform="pandas")

y_train = scaler.fit_transform(np.log(y_train))
y_test = scaler.transform(np.log(y_test))


#Preprocessing explanatory variables

numeric_features = explanatory_variables
bounded_features = ["sin_t", "cos_t"]  # don’t scale
categorical_features = ["dayofweek", "month", "day"]
features_to_Bound =  ["t", "t_squared"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])



numeric_to_bound = Pipeline([("Min_Max_Scalar",MinMaxScaler())])

# Identity passthrough for sine/cosine
bounded_transformer = "passthrough"

categorical_transformer = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])


processor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("", bounded_transformer, bounded_features),
    ("Min_Max_Bounded", numeric_to_bound, features_to_Bound),
    ("cat", categorical_transformer, categorical_features)
]).set_output(transform="pandas")

# Final pipeline
full_pipeline = Pipeline([
    ("determinist", AddDeterministicVariables(period=5)),  # add t, sin, cos, etc.
    ("processor", processor)#,("Creating Lags", ShiftSeries())                               # preprocess them properly
])
 

X_train_processed = full_pipeline.fit_transform(X_train,y_train)
X_test_processed = full_pipeline.transform(X_test)
## ("Shifted target value",ShiftSeries())

print("\n","Number of Nan value for explanatory variable (Training) is:", X_train_processed.isna().sum().sum(),"\n")
print("Number of Nan value for explanatory variable (Test) is:", X_test_processed.isna().sum().sum())

print("✅ Data preprocessing completed.")

# Path to the folder
processed_dir = "data/processed"



# Create folder if it doesn't exist
if not os.path.exists(processed_dir):
    os.makedirs(processed_dir)
    #We save our new datas 
    X_train_processed.to_csv("data/processed/X_train_processed.csv")
    X_test_processed.to_csv("data/processed/X_test_processed.csv")

    if not os.path.exists(processed_dir+"/y_train.csv") and not os.path.exists(processed_dir+"/y_test.csv"):
        y_train.to_csv("data/processed/y_train.csv")
        y_test.to_csv("data/processed/y_test.csv")

    plot_all_columns(raw_df)
# Also save the fitted pipeline for later inference


# Liste des modèles à traiter
instances = [LassoCV, LinearRegression, Prophet, RandomForestRegressor, XGBRegressor]

# DataFrame global des prédictions


for col in y_train.columns:
    
    df_all_preds = pd.DataFrame()
    for model in instances:
        print(f"\n🔍 Processing model: {model.__name__} for target: {col}")

        results = search_fit_predict(model, X_train_processed, y_train[col], X_test_processed, y_test[col], param_grid[model])


        name_instance = model.__name__
        print(f"\n🔍 Processing model: {name_instance}")

        # --- 1️⃣ Charger les hyperparamètres  ---
        best_params_path = os.path.join(PROJECT_ROOT, "result", col, name_instance, "best_params.json")
        best_params = {}


        # --- 2️⃣ Charger les prédictions ---
        result_path = os.path.join(PROJECT_ROOT, "result", col, name_instance)
        pred_path = os.path.join(result_path, "prediction_results.csv")
        all_results_path = os.path.join(PROJECT_ROOT, "result", col, "all_predictions.csv")

        if not os.path.exists(pred_path) or not os.path.exists(all_results_path):
            print(f"  ⚠️ No prediction_results.csv found for {name_instance}, skipping.")
            continue

        try:
            if os.path.exists(all_results_path):
                df_all_preds = pd.read_csv(all_results_path)
                print(f"  ✅ Loaded existing all_predictions.csv for {col}, skipping to next model.")
                continue
            else:
                df_pred = pd.read_csv(pred_path)
                print(f"  ✅ Loaded prediction_results.csv for {name_instance}")

            # 🧹 Supprimer colonne "ds" si elle existe (Prophet)
            if "ds" in df_pred.columns:
                df_pred = df_pred.drop(columns=["ds"])

            # ✅ S'assurer que la colonne est bien nommée
            col_name = f"{name_instance}"
            if col_name not in df_pred.columns:
                df_pred.columns = [col_name]

            # 🔗 Fusionner dans le dataframe global
            if df_all_preds.empty:
                df_all_preds = df_pred.copy()
            else:
                df_all_preds = pd.concat([df_all_preds, df_pred], axis=1)

        except Exception as e:
            print(f"  ❌ Error reading {pred_path}: {e}")
            continue
    
        # --- 3️⃣ Sauvegarde du fichier final ---
        y_pred, weights = EWA(df_all_preds, y_test[col], eta=0.001)
        df_all_preds["EWA_predicts"] = y_pred

        output_path = os.path.join(PROJECT_ROOT, "result", col, "all_predictions.csv")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_all_preds.to_csv(output_path, index=False)

        print(f"\n📁 All predictions saved to: {output_path}")

    plot_multi_predictions(y_train[col], y_test[col], df_all_preds)
