import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_excel("WiTC_dataset.xlsx")  # Replace with your actual file path

# Separate input (X) and output (y)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

name_map = {
    "Beam depth [mm]": "Beam depth [mm]",
    "Beam width [mm]": "Beam width [mm]",
    "Flange thickness [mm]": "Flange thickness [mm]",
    "Web thickness [mm]": "Web thickness [mm]",
    "Fillet radius [mm]": "Fillet radius [mm]",
    "x": r"Relative end distance $x$ [-]",
    "a": r"Relative plate width $a$ [-]",
    "Yield strength [MPa]": r"$f_{y}$ [MPa]",
    "Plastic strain limit [-]": r"$\varepsilon_{lim}$ [-]",
    "F_plRd [kN]": r"$F_{pl,Rd}$ [kN]",
    "F_cr [kN]": r"$F_{cr}$ [kN]",
    "alpha_cr [-]": r"$\alpha_{cr}$ [-]"
}

# Combine X and y into one DataFrame for easier plotting
data = pd.concat([X, y], axis=1)

# Plot histograms
num_features = data.shape[1]
cols = 3
rows = (num_features + cols - 1) // cols

plt.figure(figsize=(cols * 3, rows * 2))
for i, col in enumerate(df.columns):   # loop over original Excel headers
    plt.subplot(rows, cols, i + 1)
    plt.hist(data[col], bins=30, color='steelblue', edgecolor='black')
    plt.title(name_map.get(col, col))  # pretty name only for display
    plt.tight_layout()

plt.show()