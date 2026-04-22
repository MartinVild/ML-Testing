import torch
import pandas as pd
import numpy as np
import shap
from Functions import build_regression_model, descale_data
import pickle

# --- Feature name mapping ---
name_map = {
    "D [value]": "Beam depth [mm]",
    "B [value]": "Beam width [mm]",
    "tf [value]": "Flange thickness [mm]",
    "tw [value]": "Web thickness [mm]",
    "rw [value]": "Fillet radius [mm]",
    "rw": "Fillet radius [mm]",
    "x": r"Relative end distance $x$ [-]",
    "a": r"Relative plate width $a$ [-]",
    "fy": r"$f_{y}$ [MPa]",
    "epsilon_lim": r"$\varepsilon_{lim}$ [-]",
    "F_plRd_CBFEM": r"$F_{pl,Rd}$ [kN]",
    "F_cr [kN]": r"$F_{cr}$ [kN]",
    "alpha_cr [-]": r"$\alpha_{cr}$ [-]"
}

# --- Load checkpoint ---
checkpoint = torch.load('evaluation_model.pth', weights_only=False)
model_state_dict = checkpoint['model_state_dict']
input_scaler = checkpoint['input_scaler']
output_scaler = checkpoint.get('output_scaler', None)
options = checkpoint['options']

# --- Load dataset ---
df = pd.read_excel("WiTC_dataset.xlsx", sheet_name="Sheet1")
X_original = df.iloc[:, :-1]
y_original = df.iloc[:, -1].values
X = X_original.values.astype(float)

# --- Scale for model input ---
if options.get('USE_INPUT_SCALER', True) and input_scaler is not None:
    X_scaled = input_scaler.transform(X)
else:
    X_scaled = X

# --- Create DataFrames for plotting ---
X_scaled_df = pd.DataFrame(X_scaled, columns=[name_map.get(c, c) for c in X_original.columns])

if input_scaler is not None:
    X_descaled_df = pd.DataFrame(
        input_scaler.inverse_transform(X_scaled),
        columns=[name_map.get(c, c) for c in X_original.columns]
    )
else:
    X_descaled_df = X_scaled_df.copy()

# --- Rebuild model ---
num_features = X.shape[1]
model = build_regression_model(num_features, options['widest_layer_size'], options['num_layers'])
model.load_state_dict(model_state_dict)
model.eval()

# --- Prediction function for SHAP ---
def model_predict(x):
    """Compute model predictions and descale outputs if necessary."""
    if isinstance(x, pd.DataFrame):
        x = x.values
    x_tensor = torch.tensor(x, dtype=torch.float32)
    with torch.no_grad():
        y_pred = model(x_tensor).squeeze().numpy()

        # Descale output to real units
        y_pred_descaled = descale_data(
            _output_scaler=output_scaler,
            y_pred=y_pred,
            use_output_scaler=options.get("USE_OUTPUT_SCALER", False),
            use_log_output=options.get("USE_LOG_OUTPUT", False),
            use_similitude_scaling=options.get("USE_SIMILITUDE_SCALING", False),
            scaling_factors=options.get("SCALING_FACTORS", None),
            reference_length=options.get("REFERENCE_LENGTH", 200.0),
            X_original=X_original
        )
        return y_pred_descaled

# --- SHAP explainer on scaled inputs (keep as is) ---
explainer_scaled = shap.Explainer(model_predict, X_scaled_df)
shap_values_scaled = explainer_scaled(X_scaled_df)

# --- SHAP explainer on descaled inputs (for plotting in real units) ---
explainer_descaled = shap.Explainer(model_predict, X_descaled_df)
shap_values_descaled = explainer_descaled(X_descaled_df)

# --- Save both sets of SHAP values ---
with open("shap_analysis.pkl", "wb") as f:
    pickle.dump({
        "shap_values_scaled": shap_values_scaled,
        "X_scaled_df": X_scaled_df,
        "shap_values_descaled": shap_values_descaled,
        "X_descaled_df": X_descaled_df
    }, f)

print("SHAP analysis saved with both scaled and descaled features and descaled outputs.")
