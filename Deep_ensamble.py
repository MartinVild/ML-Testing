import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import time
from Functions import RelativeSquaredError, scale_data, descale_data, remove_sparse_bins, create_zoomed_plot, create_histogram_plot, build_regression_model
from torch.utils.data import TensorDataset, DataLoader

# Show additional plots and prints if True
is_debugging = False

def ensemble_predict(models, X):
    preds = []
    for m in models:
        m.eval()
        with torch.no_grad():
            preds.append(m(X).cpu().numpy().flatten())
    preds = np.vstack(preds)
    return preds.mean(axis=0), preds.std(axis=0), preds

# ==== OPTIONS ====
options = {
    'USE_DATA_FILTERING': True,
    'USE_INPUT_SCALER': True,
    'USE_OUTPUT_SCALER': True,
    'USE_SIMILITUDE_SCALER': False,
    'USE_LOG_OUTPUT': False,
    'USE_BATCHES': False,
    'widest_layer_size': 128,
    'num_layers': 4,
    'min_batch_size': 512,
    'min_epochs': 2000,
    'max_epochs': 5000,
    'lr_patience': 20,
    'early_stop_patience': 2000,
    'eval_step': 100,
    'weight_decay': 0,
    'scaling_factors': [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    'test_size': 0.2,
    'N_ENSEMBLE': 10
}

USE_DATA_FILTERING = options.get('USE_DATA_FILTERING', True)
USE_INPUT_SCALER = options.get('USE_INPUT_SCALER', True)
USE_OUTPUT_SCALER = options.get('USE_OUTPUT_SCALER', True)
USE_SIMILITUDE_SCALER = options.get('USE_SIMILITUDE_SCALER', False)
USE_LOG_OUTPUT = options.get('USE_LOG_OUTPUT', False)
USE_BATCHES = options.get('USE_BATCHES', False)
widest_layer_size = options.get('widest_layer_size', 64)
num_layers = options.get('num_layers', 3)
min_batch_size = options.get('min_batch_size', 512) 
min_epochs = options.get('min_epochs', 500)
max_epochs = options.get('max_epochs', 10000)
lr_patience = options.get('lr_patience', 20)            # patience for learning rate reduction
early_stop_patience = options.get('early_stop_patience', 500)   # number of epochs to wait for improvement
eval_step = options.get('eval_step', 100)
weight_decay = options.get('weight_decay', 1e-6)
test_size = options.get('test_size', 0.2)
N_ENSEMBLE = options.get('N_ENSEMBLE', 10)


# Scaling factors for similitude scaling
if USE_SIMILITUDE_SCALER: 
    scaling_factors = options.get('scaling_factors', None)
else:
    scaling_factors = None
# ==== OPTIONS ====

train_losses = []
biases = []
covs = []
lrs = []
best_cov = float('inf')
patience = 0
ensemble_models = []
ensemble_histories = []

# Load data from Excel
df = pd.read_excel("WiTC_dataset.xlsx")  # update to your file name/path
output = df.columns[-1]     # gets name of output feature F_plRd_CBFEM or alpha_cr 
if USE_DATA_FILTERING:
    df_full_length = len(df)
    # Remove sparse tf bins
    df_filtered_tf, tf_cutoff = remove_sparse_bins(df, 'tf [value]', bins=30, count_threshold=5)
    print(f"tf cutoff at: {tf_cutoff}")
    # Remove sparse tw bins (on the already filtered df)
    df_filtered_tw, tw_cutoff = remove_sparse_bins(df_filtered_tf, 'tw [value]', bins=30, count_threshold=5)
    print(f"tw cutoff at: {tw_cutoff}")
    # Remove sparse output bins (on the already filtered df)
    df_filtered_output, output_cutoff = remove_sparse_bins(df_filtered_tw, output, bins=30, count_threshold=5)
    print(output+f" cutoff at: {output_cutoff}")
    df = df_filtered_output
    df_length = len(df)
    print(f"Filtered data length: {df_length} (from {df_full_length})")

# Print min and max for each feature after filtering
print("\nFeature ranges after filtering:")
for col in df.columns:
    col_min = df[col].min()
    col_max = df[col].max()
    print(f"{col}: min = {col_min}, max = {col_max}")

# Create a histogram with data
# Separate input (X) and output (y)
X_originals = df.iloc[:, :-1].copy()
y_originals = df.iloc[:, -1].copy()
X = df.iloc[:, :-1].copy()
y = df.iloc[:, -1].copy().to_numpy()
feature_names = list(X.columns) + [df.columns[-1]]  # All column names including output

name_map = {
    "D [value]": "Beam depth [mm]",
    "B [value]": "Beam width [mm]",
    "tf [value]": "Flange thickness [mm]",
    "tw [value]": "Web thickness [mm]",
    "rw [value]": "Fillet radius [mm]",
    "x": r"Relative end distance $x$ [-]",
    "a": r"Relative plate width $a$ [-]",
    "fy": r"$f_{y}$ [MPa]",
    "epsilon_lim": r"$\varepsilon_{lim}$ [-]",
    "F_plRd_CBFEM": r"$F_{pl,Rd}$ [kN]",
    "F_cr [kN]": r"$F_{cr}$ [kN]",
    "alpha_cr [-]": r"$\alpha_{cr}$ [-]"
}

# Combine X and y into one DataFrame for easier plotting
data = pd.concat([X, pd.Series(y, name=output)], axis=1)

# Plot histograms
num_features = data.shape[1]
cols = 3  # Number of subplot columns
rows = (num_features + cols - 1) // cols  # Calculate number of rows

plt.figure(figsize=(cols * 3, rows * 2))
for i, col in enumerate(df.columns):   # loop over original Excel headers
    plt.subplot(rows, cols, i + 1)
    plt.hist(data[col], bins=30, color='steelblue', edgecolor='black')
    plt.title(name_map.get(col, col))  # pretty name only for display
    plt.tight_layout()
plt.savefig("Plots/Histogram.pdf", dpi=300)
if is_debugging: plt.show()


start = time.time()
# Number of features from the Excel file with dataset
num_features = X.shape[1]

# Scale/transform must be after data filtering
X, y, input_scaler, output_scaler = scale_data(X, y,
                use_input_scaler=USE_INPUT_SCALER, 
                use_output_scaler=USE_OUTPUT_SCALER,
                use_log_output=USE_LOG_OUTPUT, 
                use_similitude_scaling=USE_SIMILITUDE_SCALER,
                scaling_factors=scaling_factors,
                reference_length=200)

# Convert to tensors (ensure y is column vector)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)   # <- important: shape (n,1)

# Split into train/test
indices = np.arange(len(X))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(X, y, indices, test_size=test_size)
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


for m in range(N_ENSEMBLE):

    print(f"\n=== Training model {m+1}/{N_ENSEMBLE} ===")

    train_losses = []
    best_cov = float('inf')
    early_stop_counter = 0

    torch.manual_seed(1000 + m)
    np.random.seed(1000 + m)

    # Regression model
    model = build_regression_model(num_features, widest_layer_size, num_layers)


    # Loss and optimizer
    #criterion = nn.MSELoss()   #Mean square error function
    #criterion = nn.SmoothL1Loss()   #Use Huber Loss (Smooth L1) for Output scaler to avoid extreme loss values when y_true is near 0 (scaler has mean=0 and std=1).
    criterion = RelativeSquaredError() #Use relative error otherwise

    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=weight_decay)
    # weight_decay=1e-6 - This discourages large weights, making the model more stable.

    # Setup the LR scheduler:
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min',       # because we want to minimize loss
        factor=0.9,       # reduce LR 
        patience=lr_patience,      # wait lr_patience epochs with no improvement before reducing LR
        min_lr=0.0001      # do not go below this LR
    )


    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        
        if USE_BATCHES:
            # Use DataLoader batches
            for batch_X, batch_y in train_loader:
                y_pred = model(batch_X)
                loss = criterion(y_pred, batch_y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_X.size(0)

            epoch_loss /= len(train_dataset)
        else:
            # Use full dataset in one go (no batching)
            optimizer.zero_grad()
            y_pred = model(X_train)
            loss = criterion(y_pred, y_train)

            loss.backward()
            optimizer.step()

            epoch_loss = loss.item()

        train_losses.append(epoch_loss)

        # Step scheduler on the metric you want to minimize, e.g. CoV here:
        scheduler.step(train_losses[-1])

        if epoch % eval_step == 0:
            # === Evaluation to mark the progress ===
            model.eval()
            with torch.no_grad():
                y_pred_test_scaled = model(X_test).cpu().numpy().flatten()
                y_true_test_scaled = y_test.cpu().numpy().flatten()

                y_pred_test = descale_data(_output_scaler=output_scaler,
                                        y_pred=y_pred_test_scaled,
                                        use_output_scaler=USE_OUTPUT_SCALER,
                                        use_log_output=USE_LOG_OUTPUT,
                                        use_similitude_scaling=USE_SIMILITUDE_SCALER,
                                        scaling_factors=scaling_factors,
                                        reference_length=200.0, 
                                        X_original=X_originals.iloc[idx_test])
                y_true_test = descale_data(_output_scaler=output_scaler,
                                        y_pred=y_true_test_scaled,
                                        use_output_scaler=USE_OUTPUT_SCALER,
                                        use_log_output=USE_LOG_OUTPUT,
                                        use_similitude_scaling=USE_SIMILITUDE_SCALER,
                                        scaling_factors=scaling_factors,
                                        reference_length=200.0, 
                                        X_original=X_originals.iloc[idx_test])

                ratios = y_pred_test / y_true_test 
                bias = np.mean(ratios)
                cov = np.std(ratios) / bias
                standard_deviation = np.std(ratios)
                biases.append(bias)
                covs.append(cov)

                ratios_scaled = y_pred_test_scaled / y_true_test_scaled 
                bias_scaled = np.mean(ratios_scaled)
                cov_scaled = np.std(ratios_scaled) / bias_scaled

                current_lr = optimizer.param_groups[0]['lr']
                lrs.append(current_lr)


            if cov < best_cov:
                best_cov = cov
                early_stop_counter = 0
            else:
                early_stop_counter += eval_step
            for param_group in optimizer.param_groups:
                print(f"Epoch {epoch}, Loss = {train_losses[-1]:.6f}, Bias = {bias:.4f}, CoV = {cov:.4f}, Learning rate = {param_group['lr']}")

            if is_debugging:
                create_histogram_plot(zoom=1, y_1=y_pred_test/y_true_test, y_2=y_pred_test_scaled/y_true_test_scaled, bias_1=bias, cov_1=cov, bias_2=bias_scaled, cov_2=cov_scaled, n_1=len(y_true_test), n_2=len(y_true_test_scaled), is_debugging=is_debugging, filename="Histogram_epoch_{}.pdf".format(epoch))
                print(f"Minimal ratio of scaled: {np.min(ratios_scaled):.3f}. Minimal ratio of real: {np.min(ratios):.3f}")
                print(f"Maximal ratio of scaled: {np.max(ratios_scaled):.3f}. Maximal ratio of real: {np.max(ratios):.3f}")


        if epoch >= min_epochs and early_stop_counter >= early_stop_patience:
            print(f"Early stopping at epoch {epoch} (CoV stopped improving)")
            break

    ensemble_models.append(model)
    ensemble_histories.append(train_losses)

# ---- final ensemble evaluation here ----
y_pred_test_scaled_mean, y_pred_test_scaled_std, _ = ensemble_predict(ensemble_models, X_test)
y_true_test_scaled = y_test.cpu().numpy().flatten()

# Descale
y_pred_test = descale_data(
    _output_scaler=output_scaler,
    y_pred=y_pred_test_scaled_mean,
    use_output_scaler=USE_OUTPUT_SCALER,
    use_log_output=USE_LOG_OUTPUT,
    use_similitude_scaling=USE_SIMILITUDE_SCALER,
    scaling_factors=scaling_factors,
    reference_length=200.0,
    X_original=X_originals.iloc[idx_test]
)

y_true_test = descale_data(
    _output_scaler=output_scaler,
    y_pred=y_true_test_scaled,
    use_output_scaler=USE_OUTPUT_SCALER,
    use_log_output=USE_LOG_OUTPUT,
    use_similitude_scaling=USE_SIMILITUDE_SCALER,
    scaling_factors=scaling_factors,
    reference_length=200.0,
    X_original=X_originals.iloc[idx_test]
)

# Metrics
ratios = y_pred_test / y_true_test
bias = np.mean(ratios)
cov = np.std(ratios) / bias

print(f"Bias: {bias:.4f}, CoV: {cov:.4f}")

end = time.time()

print(f"Training time = {end - start:.4f}")

n_test = y_true_test.shape[0]


torch.save({
    "models": [m.state_dict() for m in ensemble_models],
    "input_scaler": input_scaler,
    "output_scaler": output_scaler,
    "options": options
}, "evaluation_ensemble.pth")