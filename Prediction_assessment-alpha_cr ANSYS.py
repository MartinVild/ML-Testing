import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm
import os

# --- 1. Read Excel ---
df = pd.read_excel(
    "predicted_output.xlsx",
    sheet_name="ANSYS (Pesek 2022)",
    header=1  # skip first X rows, so row X+1 becomes header
)

# Extract relevant columns
r_e_all = df.iloc[:, 27].dropna().to_numpy()      # Column B: All dataset
r_t_no_all = df.iloc[:, 35].dropna().to_numpy()   # Column C: No similitude
r_t_sim_all = df.iloc[:, 33].dropna().to_numpy()  # Column D: Similitude

# --- 2. Function to compute V_delta ---
def compute_v_delta(r_e, r_t):
    b = np.mean(r_e / r_t)
    delta = r_e / (b * r_t)
    Delta = np.log(delta)
    s2 = np.var(Delta, ddof=1)
    V_delta = np.sqrt(np.exp(s2) - 1)
    return V_delta, b  

# --- 3. Define row batches (Excel is 1-based, pandas 0-based) ---
batches = {
    "Standard": (2, 66),   # rows 3–67 in Excel
    "N": (66, 106),        # rows 67–107
    "End plate": (107, 154) # rows 108–155
}
colors = {"Standard": "blue", "N": "green", "End plate": "orange"}

# --- 4. Loop through batches ---
results = {}
for label, (start, end) in batches.items():
    r_e = r_e_all[start:end+1]
    r_t_no = r_t_no_all[start:end+1]
    r_t_sim = r_t_sim_all[start:end+1]

    # drop NaN rows if any
    mask = ~np.isnan(r_e) & ~np.isnan(r_t_no) & ~np.isnan(r_t_sim)
    r_e, r_t_no, r_t_sim = r_e[mask], r_t_no[mask], r_t_sim[mask]

    V_delta_no, b_no = compute_v_delta(r_e, r_t_no)
    V_delta_sim, b_sim = compute_v_delta(r_e, r_t_sim)

    results[label] = {
        "r_e": r_e,
        "r_t_no": r_t_no,
        "r_t_sim": r_t_sim,
        "V_delta_no": V_delta_no,
        "b_no": b_no,
        "V_delta_sim": V_delta_sim,
        "b_sim": b_sim
    }

    print(f"{label} batch:")
    print(f"  No similitude: b = {b_no:.3f}, V_delta = {V_delta_no:.3f}")
    print(f"  Similitude:    b = {b_sim:.3f}, V_delta = {V_delta_sim:.3f}")
    print()

# --- 5. Example: Combined reliability plot for 'No similitude' ---
def plot_reliability_batches(results, sim_type="no", filename="Reliability_batches.pdf"):
    output_folder = "Plots"
    os.makedirs(output_folder, exist_ok=True)
    full_path = os.path.join(output_folder, filename)

    fig, ax = plt.subplots(figsize=(5,5))
    for label, data in results.items():
        if sim_type == "no":
            r_t = data["r_t_no"]
            r_e = data["r_e"]
            b = data["b_no"]
            V_delta = data["V_delta_no"]
        else:
            r_t = data["r_t_sim"]
            r_e = data["r_e"]
            b = data["b_sim"]
            V_delta = data["V_delta_sim"]

        ax.scatter(r_t, r_e, color=colors[label], alpha=0.7,
                   label=f"{label}\n$b$={b:.3f}, $V_\\delta$={V_delta:.3f}")

    # Reference lines
    min_val = min(min(data["r_t_no"].min(), data["r_e"].min()) for data in results.values())
    max_val = max(max(data["r_t_no"].max(), data["r_e"].max()) for data in results.values())
    line_x = np.logspace(np.log10(min_val), np.log10(max_val), 200)  # log spacing
    ax.plot(line_x, line_x, 'k--', label=r'45$^\circ$ line')

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted [-]")
    ax.set_ylabel("FEA [-]")
    ax.axis('square')
    ax.grid(True, linestyle='--', alpha=0.7, which="both")
    ax.legend()
    plt.tight_layout()
    plt.savefig(full_path, format="pdf")
    plt.show()

# Plot combined reliability for "No similitude"
plot_reliability_batches(results, sim_type="no", filename="Reliability_no_batches.pdf")

# Plot combined reliability for "Similitude"
plot_reliability_batches(results, sim_type="sim", filename="Reliability_sim_batches.pdf")