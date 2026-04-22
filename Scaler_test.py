import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import time
from Functions import RelativeSquaredError, scale_data, descale_data, remove_sparse_bins, create_zoomed_plot
from torch.utils.data import TensorDataset, DataLoader


is_debugging = False


# ==== OPTIONS ====
options = {
    'USE_DATA_FILTERING': True,
    'USE_INPUT_SCALER': True,
    'USE_OUTPUT_SCALER': True,
    'USE_SIMILITUDE_SCALER': False,
    'USE_LOG_OUTPUT': False,
    'USE_BATCHES': False,
    'min_batch_size': 512,
    'min_epochs': 2000,
    'max_epochs': 5000,
    'lr_patience': 20,
    'early_stop_patience': 1000,
    'eval_step': 50,
    'weight_decay': 0,
    'scaling_factors': [1, 1, 1, 1, 1, 0, 0, 0, 0, 2]
}

USE_DATA_FILTERING = options.get('USE_DATA_FILTERING', False)
USE_INPUT_SCALER = options.get('USE_INPUT_SCALER', False)
USE_OUTPUT_SCALER = options.get('USE_OUTPUT_SCALER', False)
USE_SIMILITUDE_SCALER = options.get('USE_SIMILITUDE_SCALER', False)
USE_LOG_OUTPUT = options.get('USE_LOG_OUTPUT', False)
USE_BATCHES = options.get('USE_BATCHES', False)
min_batch_size = options.get('min_batch_size', 512) 
min_epochs = options.get('min_epochs', 500)
max_epochs = options.get('max_epochs', 10000)
lr_patience = options.get('lr_patience', 20)            # patience for learning rate reduction
early_stop_patience = options.get('early_stop_patience', 500)   # number of epochs to wait for improvement
eval_step = options.get('eval_step', 20)
weight_decay = options.get('weight_decay', 1e-6)


# Scaling factors for similitude scaling
if USE_SIMILITUDE_SCALER: 
    scaling_factors = options.get('scaling_factors', None)
else:
    scaling_factors = None
# ==== OPTIONS ====

train_losses = []
biases = []
covs = []
best_cov = float('inf')
patience = 0

# Load data from Excel
df = pd.read_excel("WiTC_dataset.xlsx")  # update to your file name/path
if USE_DATA_FILTERING:
    df_full_length = len(df)
    # Remove sparse tf bins
    df_filtered_tf, tf_cutoff = remove_sparse_bins(df, 'tf [value]', bins=30, count_threshold=5)
    print(f"tf cutoff at: {tf_cutoff}")
    # Remove sparse tw bins (on the already filtered df)
    df_filtered_tw, tw_cutoff = remove_sparse_bins(df_filtered_tf, 'tw [value]', bins=30, count_threshold=5)
    print(f"tw cutoff at: {tw_cutoff}")
    # Remove sparse F_plRd_CBFEM bins (on the already filtered df)
    df_filtered_F_plRd_CBFEM, F_plRd_CBFEM_cutoff = remove_sparse_bins(df_filtered_tw, ' F_plRd_CBFEM', bins=30, count_threshold=5)
    print(f"F_plRd_CBFEM cutoff at: {F_plRd_CBFEM_cutoff}")
    df = df_filtered_F_plRd_CBFEM
    df_length = len(df)
    print(f"Filtered data length: {df_length} (from {df_full_length})")

# Create a histogram with data
# Separate input (X) and output (y)
X_originals = df.iloc[:, :-1]
y_originals = df.iloc[:, -1]
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
feature_names = list(X.columns) + [df.columns[-1]]  # All column names including output

# Combine X and y into one DataFrame for easier plotting
data = pd.concat([X, y], axis=1)

# Plot histograms
num_features = data.shape[1]
cols = 4  # Number of subplot columns
rows = (num_features + cols - 1) // cols  # Calculate number of rows

plt.figure(figsize=(cols * 4, rows * 3))
for i, col in enumerate(feature_names):
    plt.subplot(rows, cols, i + 1)
    plt.hist(data[col], bins=30, color='steelblue', edgecolor='black')
    plt.title(col)
    plt.tight_layout()
plt.savefig("Plots/Histogram.png", dpi=300)
if is_debugging: plt.show()


# Split input (X) and output (y) as NumPy arrays
num_features = X.shape[1]


# Scale/transform
X, y, input_scaler, output_scaler = scale_data(X, y,
                use_input_scaler=USE_INPUT_SCALER, 
                use_output_scaler=USE_OUTPUT_SCALER,
                use_log_output=USE_LOG_OUTPUT, 
                use_similitude_scaling=USE_SIMILITUDE_SCALER,
                scaling_factors=scaling_factors,
                reference_length=200.0)

# Convert to tensors (ensure y is column vector)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)   # <- important: shape (n,1)

# Split into train/test
indices = np.arange(len(X))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(X, y, indices, test_size=0.3)
idx_all = np.concatenate([idx_train, idx_test])

#, random_state=42 - will split data everytime the same
batch_size = min(min_batch_size, len(X_train))

# Wrap tensors in a dataset
train_dataset = TensorDataset(X_train, y_train)

# Create a DataLoader
if USE_BATCHES:
    batch_size = min(min_batch_size, len(X_train))
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


with torch.no_grad():
    y_pred_test = y_test.cpu().numpy().flatten() 
    y_true_test = y_test.cpu().numpy().flatten() 

    y_pred_test = descale_data(_output_scaler=output_scaler,
                            y_pred=y_pred_test,
                            use_output_scaler=USE_OUTPUT_SCALER,
                            use_log_output=USE_LOG_OUTPUT,
                            use_similitude_scaling=USE_SIMILITUDE_SCALER,
                            scaling_factors=scaling_factors,
                            reference_length=200.0, 
                            X_original=X_originals.iloc[idx_test])
    y_true_test = descale_data(_output_scaler=output_scaler,
                            y_pred=y_true_test,
                            use_output_scaler=USE_OUTPUT_SCALER,
                            use_log_output=USE_LOG_OUTPUT,
                            use_similitude_scaling=USE_SIMILITUDE_SCALER,
                            scaling_factors=scaling_factors,
                            reference_length=200.0, 
                            X_original=X_originals.iloc[idx_test])

    ratios = y_true_test / y_pred_test
    bias = np.mean(ratios)
    cov = np.std(ratios) / bias
    standard_deviation = np.std(ratios)
    biases.append(bias)
    covs.append(cov)



with torch.no_grad():
    y_pred_test = y_test.cpu().numpy().flatten() 
    y_true_test = y_test.cpu().numpy().flatten() 

    y_pred_test = descale_data(_output_scaler=output_scaler,
                                y_pred=y_pred_test,
                                use_output_scaler=USE_OUTPUT_SCALER,
                                use_log_output=USE_LOG_OUTPUT,
                                use_similitude_scaling=USE_SIMILITUDE_SCALER,
                                scaling_factors=scaling_factors,
                                reference_length=200.0, 
                                X_original=X_originals.iloc[idx_test])
    y_true_test = descale_data(_output_scaler=output_scaler,
                                y_pred=y_true_test,
                                use_output_scaler=USE_OUTPUT_SCALER,
                                use_log_output=USE_LOG_OUTPUT,
                                use_similitude_scaling=USE_SIMILITUDE_SCALER,
                                scaling_factors=scaling_factors,
                                reference_length=200.0, 
                                X_original=X_originals.iloc[idx_test])

    ratios = y_true_test / y_pred_test
    bias = np.mean(ratios)
    cov = np.std(ratios) / bias
    print(f"Bias: {bias:.4f}, CoV: {cov:.4f}")



n_test = y_true_test.shape[0]

# Plot true vs predicted of test data
y_pred_all=None
y_pred_all=None
bias_all=None
cov_all=None
n_all=None
create_zoomed_plot(1, y_pred_all, y_pred_all, y_pred_test, y_true_test, bias, cov, bias_all, cov_all, n_all, is_debugging, "Test_data.png")

# Predict all
with torch.no_grad():
    y_pred_all = y.cpu().numpy().flatten()
    y_true_all = y.cpu().numpy().flatten()
    y_pred_all = descale_data(_output_scaler=output_scaler,y_pred=y_pred_all, use_output_scaler=USE_OUTPUT_SCALER, use_log_output=USE_LOG_OUTPUT, use_similitude_scaling=USE_SIMILITUDE_SCALER, scaling_factors=scaling_factors, reference_length=200.0, X_original=X_originals)
    y_true_all = descale_data(_output_scaler=output_scaler,y_pred=y_true_all, use_output_scaler=USE_OUTPUT_SCALER, use_log_output=USE_LOG_OUTPUT, use_similitude_scaling=USE_SIMILITUDE_SCALER, scaling_factors=scaling_factors, reference_length=200.0, X_original=X_originals)


    ratios_all = y_true_all / y_pred_all
    bias_all = np.mean(ratios_all)
    cov_all = np.std(ratios_all) / bias_all
n_all = y_true_all.shape[0]

# Plot true vs predicted of all data
create_zoomed_plot(1, y_pred_all, y_true_all, y_pred_test, y_true_test, bias, cov, bias_all, cov_all, n_all, is_debugging, "All_data.png")
# Plot true vs predicted of all data with zoom
create_zoomed_plot(0.2, y_pred_all, y_true_all, y_pred_test, y_true_test, bias, cov, bias_all, cov_all, n_all, is_debugging, "Zoomed_plot.png")

