import juliacall
import torch
import torch.nn as nn
import numpy as np
from pysr import PySRRegressor
import pandas as pd

# Define the same model architecture
model = nn.Sequential(
    nn.Linear(6, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

# Load saved weights
model.load_state_dict(torch.load('my_model.pth'))
model.eval()

# Load data from Excel
df = pd.read_excel("WiTC_dataset.xlsx")  # update to your file name/path
X = df.iloc[:, :-1].values  # input features

# Get neural net predictions
with torch.no_grad():
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_pred_nn = model(X_tensor).numpy().flatten()

Formula_approximation = PySRRegressor(
    niterations=100,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["exp", "log", "sqrt", "sin", "cos"],
    model_selection="best",  # or "accuracy"
    loss="loss(x, y) = (x - y)^2"
)

Formula_approximation.fit(X, y_pred_nn)

result = Formula_approximation.get_best()

with open('full_formulas.txt', 'w', encoding='utf-8') as f:
    for idx, row in result.iterrows():
        full_formula = row['formula']  # get full formula string (no truncation here)
        f.write(f"Rank {idx+1} formula:\n{full_formula}\n\n")

print(Formula_approximation)