import torch
import pandas as pd
import numpy as np
from Functions import build_regression_model, descale_data 
from openpyxl import load_workbook

output_file = "predicted_output.xlsx"
base_sheet = "Predictions"

# Load evaluation model
checkpoint = torch.load('evaluation_model.pth', weights_only=False)
model_state_dict = checkpoint['model_state_dict']
input_scaler = checkpoint['input_scaler']
output_scaler = checkpoint['output_scaler']
options = checkpoint['options']

# Load dataset
df = pd.read_excel("WiTC_dataset2.xlsx", sheet_name="For_prediction")
X_original = df.iloc[:, :-1]
y_original = df.iloc[:, -1].values  # numpy array

# Extract options
USE_INPUT_SCALER = options.get('USE_INPUT_SCALER', True)
USE_OUTPUT_SCALER = options.get('USE_OUTPUT_SCALER', True)
USE_LOG_OUTPUT = options.get('USE_LOG_OUTPUT', False)
USE_SIMILITUDE_SCALER = options.get('USE_SIMILITUDE_SCALER', False)
scaling_factors = options.get('scaling_factors', None)
reference_length = options.get('reference_length', 200.0)

# Prepare input array (make a safe copy)
X_orig_df = X_original.copy()
X = X_orig_df.values.astype(float)  # independent numpy array

# Extract similitude settings from saved options
USE_SIMILITUDE_SCALER = options.get('USE_SIMILITUDE_SCALER', False)
scaling_factors = options.get('scaling_factors', None)
reference_length = options.get('reference_length', 200.0)

# --- Apply similitude scaling to inputs BEFORE using input_scaler ---
if USE_SIMILITUDE_SCALER:
    if scaling_factors is None:
        raise ValueError("scaling_factors must be present in options for similitude scaling at inference")
    scaling_factors = np.asarray(scaling_factors, dtype=float)
    X_factors = scaling_factors[:-1]            # length = n_features
    # original D values
    D_orig = X[:, 0].copy()
    L = D_orig / reference_length               # length ratio (per-row)

    # divide other columns by L**factor (same as training)
    for i in range(1, X.shape[1]):
        X[:, i] /= (L ** X_factors[i])

    # force D to reference length (same as training)
    X[:, 0] = reference_length

# --- Now apply saved input scaler (if any) ---
if USE_INPUT_SCALER and input_scaler is not None:
    X_scaled = input_scaler.transform(X)
else:
    X_scaled = X

# Build model and load weights
num_features = X.shape[1]
model = build_regression_model(
    num_features,
    options['widest_layer_size'],
    options['num_layers']
)
model.load_state_dict(model_state_dict)
model.eval()

# Predict (in scaled space)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
with torch.no_grad():
    y_pred_scaled = model(X_tensor).squeeze().numpy()

# Descale predictions back to original physical space
y_pred = descale_data(
    _output_scaler=output_scaler,
    y_pred=y_pred_scaled,
    use_output_scaler=USE_OUTPUT_SCALER,
    use_log_output=USE_LOG_OUTPUT,
    use_similitude_scaling=USE_SIMILITUDE_SCALER,
    scaling_factors=scaling_factors,
    reference_length=reference_length,
    X_original=X_original
)

# Save predictions
df_out = X_original.copy()
df_out['Original_y'] = y_original
df_out['Predicted'] = y_pred

try:
    wb = load_workbook(output_file)
    existing = wb.sheetnames
    i = 1
    sheet_name = f"{base_sheet}_{i}"
    while sheet_name in existing:
        i += 1
        sheet_name = f"{base_sheet}_{i}"
except FileNotFoundError:
    sheet_name = base_sheet

with pd.ExcelWriter(output_file, mode="a", engine="openpyxl", if_sheet_exists="new") as writer:
    df_out.to_excel(writer, sheet_name=sheet_name, index=False)

print(f"Predictions saved to {output_file} in sheet '{sheet_name}'")
