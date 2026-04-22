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

if __name__ == "__main__":
    # Quick dummy test
    df = pd.read_excel("WiTC_dataset.xlsx")

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # --- Scale data ---
    X_s, y_s, input_scaler, output_scaler = scale_data(
        X, y,
        use_input_scaler=True,
        use_output_scaler=True,
        use_similitude_scaling=False,
        use_log_output=False,
        scaling_factors=[1,1,1,1,1,0,0,0,0,2]
    )

    # --- Descale data ---
    y_back = descale_data(
        _output_scaler=output_scaler,   # pass the scaler here
        y_pred=y_s,
        use_output_scaler=True,
        use_similitude_scaling=False,
        use_log_output=False,
        scaling_factors=[1,1,1,1,1,0,0,0,0,2],
        X_original=X
    )

    print("Original y:", y.values)
    print("Recovered y:", y_back)
    print("Max abs diff:", np.max(np.abs(y_back - y)))

def test_train_test_split():
    from math import ceil

    df = pd.read_excel("WiTC_dataset.xlsx")
    X = df.drop(columns="F_plRd_CBFEM")
    y = df["F_plRd_CBFEM"]
    indices = np.arange(len(X))

    test_size = 0.3
    random_state = 42

    X_train, X_test, y_train, y_test, idx_train_split, idx_test_split = train_test_split(
        X, y, indices, test_size=test_size, random_state=random_state
    )

    N = len(X)

    if isinstance(test_size, float):
        expected_test_size = ceil(N * test_size)   # sklearn uses ceil here
    else:
        expected_test_size = test_size

    expected_train_size = N - expected_test_size

    assert len(idx_train_split) == expected_train_size, (
        f"Expected train size {expected_train_size}, got {len(idx_train_split)}"
    )
    assert len(idx_test_split) == expected_test_size, (
        f"Expected test size {expected_test_size}, got {len(idx_test_split)}"
    )
    assert set(idx_train_split).isdisjoint(set(idx_test_split)), "Train/test indices overlap!"
    assert set(idx_train_split).union(set(idx_test_split)) == set(indices), "Some indices missing!"

    print("Train/test split test passed!")


#test_train_test_split()
