import os
import argparse
import pandas as pd
from sklearn.pipeline import Pipeline
from data import make_dataset
from utils.config import explanatory_variables
from utils.paths import RAW_DATA
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler 
from sklearn.impute import SimpleImputer
from data.data_preprocessing import AddDeterministicVariables, ShiftSeries
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from visualization.plot import plot_all_columns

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
y = raw_df[["BNP Paribas"]]

# Chronological split index
split_idx = int(len(raw_df) * 0.7)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
print("Train size:", X_train.shape, y_train.shape)
print("Test size:", X_test.shape, y_test.shape)
print("Number of Nan value for explanatory variable before preprocessing is:", X.isna().sum().sum(),"\n")

# PREPROCESSING TARGET VARIABLES
scaler = MinMaxScaler().set_output(transform="pandas")
y = scaler.fit_transform(np.log(y))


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
y_train.to_csv("data/processed/y_train.csv")
y_test.to_csv("data/processed/y_test.csv")

plot_all_columns(raw_df)
# Also save the fitted pipeline for later inference

