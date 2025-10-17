import plotly.graph_objects as go

def plot_all_models_stress(y_true_dict, baseline_preds_dict, stress_preds_dict, title="Stress Testing Dashboard"):
    """
    y_true_dict: {target_name: pd.Series}  e.g., {"BNP Paribas": y_test_series}
    baseline_preds_dict: {model_name: pd.Series or np.array}
    stress_preds_dict: {model_name: {scenario_name: pd.Series or np.array}}

    Plots all models and all stress scenarios in one interactive Plotly figure.
    """
    fig = go.Figure()
    colors = ["red", "orange", "green", "blue", "purple", "brown", "pink", "cyan"]
    
    for model_idx, (model_name, baseline_pred) in enumerate(baseline_preds_dict.items()):
        # Baseline
        fig.add_trace(go.Scatter(
            y=baseline_pred,
            x=y_true_dict[list(y_true_dict.keys())[0]].index,
            mode="lines",
            name=f"{model_name} Baseline",
            line=dict(color="black")
        ))
        
        # Stress scenarios
        stress_dict = stress_preds_dict.get(model_name, {})
        for i, (scenario_name, y_pred) in enumerate(stress_dict.items()):
            fig.add_trace(go.Scatter(
                y=y_pred,
                x=y_true_dict[list(y_true_dict.keys())[0]].index,
                mode="lines",
                name=f"{model_name} {scenario_name}",
                line=dict(color=colors[i % len(colors)], dash="dash")
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Predictions",
        legend_title="Model / Scenario",
        template="plotly_white",
        height=700,
        width=1200
    )
    fig.show()

def plot_stress_vs_baseline(y_true, baseline_pred, stress_dict, title="Stress Testing"):
    """
    Plot baseline vs multiple stressed predictions
    stress_dict = {scenario_name: y_pred_array}
    """
    fig = go.Figure()
    
    # Baseline
    fig.add_trace(go.Scatter(
        y=baseline_pred,
        x=y_true.index,
        mode="lines",
        name="Baseline",
        line=dict(color="black")
    ))
    
    # Stress scenarios
    colors = ["red", "orange", "green", "blue", "purple"]
    for i, (scenario_name, y_pred) in enumerate(stress_dict.items()):
        fig.add_trace(go.Scatter(
            y=y_pred,
            x=y_true.index,
            mode="lines",
            name=scenario_name,
            line=dict(color=colors[i % len(colors)], dash="dash")
        ))
    
    fig.update_layout(title=title, xaxis_title="Time", yaxis_title="Prediction",
                      legend_title="Scenario", template="plotly_white")
    fig.show()
