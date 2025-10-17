import os
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from itertools import product
from collections import defaultdict
from models.predict import search_fit_predict, EWA
from utils.maths import score
from visualization.plot import plot_multi_predictions

# --- 🧩 Worker function: one (model, target) combination ---
def process_model_target(model, col, 
                         X_train, y_train, 
                         X_test, y_test, 
                         scalar, param_grid, 
                         project_root):

    print(f"\n🔍 Processing model: {model.__name__} for target: {col}")

    # 1️⃣ Fit + predict
    model_, y_pred_, best_params = search_fit_predict(
        model,
        X_train,
        y_train[col],
        X_test,
        y_test[col],
        param_grid[model]
    )

    # 2️⃣ Inverse transform + exp
    true_pred = np.exp(scalar[col].inverse_transform(y_pred_).flatten())
    y_pred = pd.Series(true_pred, index=y_test.index, name=model.__name__)

    print(y_test)
    print(y_pred)


    # 3️⃣ Scoring
    score_value = score(y_test[col], y_pred)
    
    print(f"Model: {model.__name__}, Target: {col}")
    print(" | ".join(f"{k}: {v:.4f}" for k, v in score_value.items()))

    print(" | ".join(f"{k}: {v:.4f}" for k, v in best_params.items()))

    # 4️⃣ Save score
    result_path = os.path.join(project_root, "result", col, model.__name__)
    os.makedirs(result_path, exist_ok=True)

    score_path = os.path.join(result_path, "score_prediction.json")
    with open(score_path, "w") as f:
        json.dump(score_value, f, indent=4)

    score_path = os.path.join(result_path, "best_params.json")
    with open(best_params, "w") as f:
        json.dump(best_params, f, indent=4)

    # Return results for aggregation
    return {
        "col": col,
        "model": model.__name__,
        "y_pred": y_pred,
        "score": score_value, "best_params": best_params
    }



# --- ⚡ Parallel execution ---
def run_all_models(instances, y_train_processed, X_train_processed,
                   X_test_processed, y_test_processed,
                   scalar, param_grid, project_root, y_test, y):

    # Prepare all combinations (target × model)
    combos = list(product(y_train_processed.columns, instances))

    print(f"\n🚀 Launching {len(combos)} model-target combinations...")

    # Run in parallel with progress bar
    results = Parallel(n_jobs=-1, verbose=0)(
        delayed(process_model_target)(
            model, col,
            X_train_processed, y_train_processed,
            X_test_processed, y_test,
            scalar, param_grid,
            project_root
        )
        for col, model in tqdm(combos, desc="Training models")
    )

    # Aggregate results
    dict_values_pred = defaultdict(pd.DataFrame)

    for res in filter(None, results):
        col = res["col"]
        y_pred = res["y_pred"]
        dict_values_pred[col] = pd.concat([dict_values_pred[col], y_pred], axis=1)

    # --- 3️⃣ EWA and save per target ---
    for col in y_train_processed.columns:
        if col not in dict_values_pred:
            print(f"⚠️ No results for {col}")
            continue

        y_pred_ewa, weights = EWA(dict_values_pred[col], y_test[col], eta=0.001)
        dict_values_pred[col]["EWA_predicts"] = y_pred_ewa
        dict_values_pred[col].set_index(y_test.index, inplace=True)

        output_path = os.path.join(project_root, "result", col, "all_predictions.csv")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        dict_values_pred[col].to_csv(output_path, index=True)

        print(f"\n📁 All predictions saved to: {output_path}")

        # Plot results
        plot_multi_predictions(y[col], dict_values_pred[col],show=True)

    print("\n✅ All models processed successfully.")
    return dict_values_pred
