import os
import torch
import pandas as pd
import numpy as np

from Functions import build_regression_model, descale_data
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
import matplotlib.pyplot as plt

output_file = "predicted_output.xlsx"
base_sheet = "Predictions"

# Load ensemble checkpoint
checkpoint = torch.load("evaluation_ensemble.pth", weights_only=False)
model_states = checkpoint["models"]  # list of state_dicts
input_scaler = checkpoint["input_scaler"]
output_scaler = checkpoint["output_scaler"]
options = checkpoint["options"]

# Load dataset
df = pd.read_excel("WiTC_dataset2.xlsx", sheet_name="For_prediction")
X_original = df.iloc[:, :-1]
y_original = df.iloc[:, -1].values  # optional: original target for comparison

# Extract options
USE_INPUT_SCALER = options.get("USE_INPUT_SCALER", True)
USE_OUTPUT_SCALER = options.get("USE_OUTPUT_SCALER", True)
USE_LOG_OUTPUT = options.get("USE_LOG_OUTPUT", False)
USE_SIMILITUDE_SCALER = options.get("USE_SIMILITUDE_SCALER", False)
scaling_factors = options.get("scaling_factors", None)
reference_length = options.get("reference_length", 200.0)

# Prepare input array
X = X_original.values.astype(float)

# --- Apply similitude scaling (if enabled) ---
if USE_SIMILITUDE_SCALER:
    if scaling_factors is None:
        raise ValueError("scaling_factors required for similitude scaling at inference")
    scaling_factors = np.asarray(scaling_factors, dtype=float)
    X_factors = scaling_factors[:-1]  # length = n_features

    D_orig = X[:, 0].copy()
    L = D_orig / reference_length
    for i in range(1, X.shape[1]):
        X[:, i] /= (L ** X_factors[i])
    X[:, 0] = reference_length

# --- Apply saved input scaler (if any) ---
if USE_INPUT_SCALER and input_scaler is not None:
    X_scaled = input_scaler.transform(X)
else:
    X_scaled = X

# --- Build and load all models ---
num_features = X.shape[1]
ensemble_models = []
for state in model_states:
    model = build_regression_model(
        num_features,
        options["widest_layer_size"],
        options["num_layers"],
    )
    model.load_state_dict(state)
    model.eval()
    ensemble_models.append(model)

# --- Ensemble predictions ---
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

preds_list = []
with torch.no_grad():
    for model in ensemble_models:
        preds_list.append(model(X_tensor).squeeze().cpu().numpy())

preds_array = np.vstack(preds_list)  # shape = (n_models, n_samples)
y_pred_mean_scaled = preds_array.mean(axis=0)
y_pred_std_scaled = preds_array.std(axis=0)  # epistemic uncertainty in scaled space

# --- Descale mean/std to original space ---
y_pred_mean = descale_data(
    _output_scaler=output_scaler,
    y_pred=y_pred_mean_scaled,
    use_output_scaler=USE_OUTPUT_SCALER,
    use_log_output=USE_LOG_OUTPUT,
    use_similitude_scaling=USE_SIMILITUDE_SCALER,
    scaling_factors=scaling_factors,
    reference_length=reference_length,
    X_original=X_original,
)

y_pred_std = descale_data(
    _output_scaler=output_scaler,
    y_pred=y_pred_std_scaled,
    use_output_scaler=USE_OUTPUT_SCALER,
    use_log_output=USE_LOG_OUTPUT,
    use_similitude_scaling=USE_SIMILITUDE_SCALER,
    scaling_factors=scaling_factors,
    reference_length=reference_length,
    X_original=X_original,
)

# === Compute min/max envelope across ensemble members in ORIGINAL space (for light band) ===
preds_original_list = []
for k in range(preds_array.shape[0]):
    preds_original_list.append(
        descale_data(
            _output_scaler=output_scaler,
            y_pred=preds_array[k, :],
            use_output_scaler=USE_OUTPUT_SCALER,
            use_log_output=USE_LOG_OUTPUT,
            use_similitude_scaling=USE_SIMILITUDE_SCALER,
            scaling_factors=scaling_factors,
            reference_length=reference_length,
            X_original=X_original,
        )
    )

preds_original_array = np.vstack(preds_original_list)  # (n_models, n_samples)
y_pred_min = preds_original_array.min(axis=0)
y_pred_max = preds_original_array.max(axis=0)

# --- Build output dataframe (single, final) ---
df_out = X_original.copy()
df_out["Original_y"] = y_original
df_out["Predicted"] = y_pred_mean
df_out["Predicted_std"] = y_pred_std
df_out["Predicted_min"] = y_pred_min
df_out["Predicted_max"] = y_pred_max

# --- Determine a new sheet name + writer mode ---
file_exists = os.path.exists(output_file)
if file_exists:
    wb = load_workbook(output_file)
    existing = wb.sheetnames
    i = 1
    sheet_name = f"{base_sheet}_{i}"
    while sheet_name in existing:
        i += 1
        sheet_name = f"{base_sheet}_{i}"
    writer_mode = "a"
else:
    sheet_name = base_sheet
    writer_mode = "w"

# --- Write table ---
if writer_mode == "a":
    with pd.ExcelWriter(output_file, mode="a", engine="openpyxl", if_sheet_exists="new") as writer:
        df_out.to_excel(writer, sheet_name=sheet_name, index=False)
else:
    with pd.ExcelWriter(output_file, mode="w", engine="openpyxl") as writer:
        df_out.to_excel(writer, sheet_name=sheet_name, index=False)

# === Create plot (index vs Predicted) with uncertainty bands ===
plot_path = f"prediction_plot_{sheet_name}.png"
x = np.arange(len(df_out), dtype=int)
y = df_out["Predicted"].to_numpy(dtype=float)
y_std = df_out["Predicted_std"].to_numpy(dtype=float)
ymin = df_out["Predicted_min"].to_numpy(dtype=float)
ymax = df_out["Predicted_max"].to_numpy(dtype=float)

fig, ax = plt.subplots(figsize=(10, 4.5))

# Mean prediction (blue line)
line_mean, = ax.plot(
    x, y,
    color="blue",
    linewidth=1.8,
    label="Prediction (mean)"
)

# Light band: min/max envelope
band_minmax = ax.fill_between(
    x, ymin, ymax,
    color="blue",
    alpha=0.2,
    label="Ensemble min-max"
)

# Dark band: mean ± std
band_std = ax.fill_between(
    x, y - y_std, y + y_std,
    color="blue",
    alpha=0.4,
    label="Mean +/- std"
)

ax.set_xlabel("Index")
ax.set_ylabel("Predicted resistance")
ax.set_title("Ensemble prediction with uncertainty bands")
ax.grid(True, alpha=0.3)

ax.legend(loc="best")

fig.tight_layout()
fig.savefig(plot_path, dpi=200)
plt.close(fig)

# --- Insert plot into Excel (below the table) ---
wb = load_workbook(output_file)
ws = wb[sheet_name]

n_rows = len(df_out) + 1  # +1 header row
anchor_cell = f"A{n_rows + 4}"  # some spacing under the table

img = XLImage(plot_path)
img.width = 900
img.height = 400
ws.add_image(img, anchor_cell)

wb.save(output_file)

print(f"Ensemble predictions + plot saved to {output_file} in sheet '{sheet_name}'")