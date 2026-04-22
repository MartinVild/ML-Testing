import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm
import os

# --- 1. Read Excel ---
df = pd.read_excel(
    "WiTC_dataset2.xlsx",
    sheet_name="ANSYS (Pesek 2022)",
    header=2  # skip first X rows, so row X+1 becomes header
)

# Extract relevant columns
r_e = df.iloc[:, 28].dropna().to_numpy()      # Column B: All dataset
r_t_no = df.iloc[:, 43].dropna().to_numpy()   # Column C: No similitude
r_t_sim = df.iloc[:, 31].dropna().to_numpy()  # Column D: Similitude

# --- 2. Function to compute V_delta ---
def compute_v_delta(r_e, r_t):
    b = np.mean(r_e / r_t)
    delta = r_e / (b * r_t)
    Delta = np.log(delta)
    s2 = np.var(Delta, ddof=1)
    V_delta = np.sqrt(np.exp(s2) - 1)
    return V_delta, b  

V_delta_no, b_no = compute_v_delta(r_e, r_t_no)
V_delta_sim, b_sim = compute_v_delta(r_e, r_t_sim)

print("V_delta (No similitude) =", V_delta_no)
print("V_delta (Similitude)    =", V_delta_sim)

def plot_histogram(r_e, r_t, title, filename):
    """
    Histogram of predictions vs ground truth.
    r_e : ground truth (FEA)
    r_t : ML prediction
    """
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    output_folder = "Plots"
    os.makedirs(output_folder, exist_ok=True)
    full_path = os.path.join(output_folder, filename)
    # --- Ratio for histogram ---
    ratio = r_e / r_t  # FEA / ML

    # --- Compute CoV (V_delta) ---
    b = np.mean(r_e / r_t)          # bias factor: mean(pred / FEA)
    delta = r_e / (b * r_t)         # normalized error
    Delta = np.log(delta)
    s2 = np.var(Delta, ddof=1)
    V_delta = np.sqrt(np.exp(s2) - 1)

    # --- Histogram ---
    plt.figure(figsize=(4, 3))
    plt.hist(ratio, bins=30, color="blue", edgecolor="black",
             density=True, alpha=0.6)

    # --- Normal fit ---
    mu, sigma = norm.fit(ratio)
    x_vals = np.linspace(min(ratio), max(ratio), 200)
    pdf_norm = norm.pdf(x_vals, mu, sigma)

    # --- Lognormal fit ---
    shape, loc, scale = lognorm.fit(ratio, floc=0)
    pdf_lognorm = lognorm.pdf(x_vals, shape, loc=loc, scale=scale)

    # --- Overlay PDFs with CoV in legend ---
    label = f'Normal fit\n$b={b:.3f}$\n$V_\\delta={V_delta:.3f}$'
    plt.plot(x_vals, pdf_norm, "r-", lw=2, label = label)
    plt.plot(x_vals, pdf_lognorm, "g--", lw=2, label="Lognormal fit")

    # --- Labels ---
    plt.xlabel(r"$r_{\mathrm{FEA}} / r_{\mathrm{DNN}}$")
    plt.ylabel("Density")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()

    # --- Save plot ---
    os.makedirs("Plots", exist_ok=True)
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    plt.savefig(full_path, format="pdf")
    plt.show()
    plt.close()

plot_histogram(r_e, r_t_no, "Histogram - No similitude",
               "Histogram_no_similitude.pdf")
plot_histogram(r_e, r_t_sim, "Histogram - Similitude",
               "Histogram_similitude.pdf")

def plot_reliability(r_e, r_t, b, V_delta, filename, title="Calculated vs Predicted"):
    """
    Reliability plot: FEA (r_e) vs predictions (r_t).

    r_e : array, FEA (All dataset)
    r_t : array, predictions (No similitude or Similitude)
    b : float, bias factor
    V_delta : float, coefficient of variation of error
    filename : str, output PDF file (saved in Plots/)
    title : str, plot title
    """
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    output_folder = "Plots"
    os.makedirs(output_folder, exist_ok=True)
    full_path = os.path.join(output_folder, filename)

    n = len(r_t)
    min_val = min(np.min(r_t), np.min(r_e))
    max_val = max(np.max(r_t), np.max(r_e))
    line_x = np.linspace(min(r_t.min(), r_e.min()), max(r_t.max(), r_e.max()), 200)

    legend_label = (
        f"{title}\n"
        f"$n$={n}\n"
        f"$b$={b:.3f}\n"
        f"$V_\\delta$={V_delta:.3f}"
    )

    fig, ax = plt.subplots(figsize=(4,4))
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color('gray')

    # Scatter
    ax.plot(r_t, r_e, 'o', color='blue', label=legend_label)  # x = prediction, y = FEA
    ax.set_xlabel("Predicted [kN]")  # r_t
    ax.set_ylabel("FEA [kN]")        # r_e

    # Reference lines
    ax.plot(line_x, line_x, 'k--', label=r'45$^\circ$ line')
    ax.plot(line_x, 1.1*line_x, 'r--')
    ax.plot(line_x, 0.9*line_x, 'r--', label=r'$\pm 10\%$ error')
    ax.axis('square')
    ax.grid(True, linestyle='--', dashes=(10,5))
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(full_path, format='pdf')
    plt.show()
    plt.close(fig)

# Plot reliability for No similitude
plot_reliability(
    r_e=r_e,
    r_t=r_t_no,
    b=b_no,
    V_delta=V_delta_no,
    filename="Reliability_no_similitude.pdf",
    title = r"$r_{\mathrm{FEA}} / r_{\mathrm{DNN}}$"
)

# Plot reliability for Similitude
plot_reliability(
    r_e=r_e,
    r_t=r_t_sim,
    b=b_sim,
    V_delta=V_delta_sim,
    filename="Reliability_similitude.pdf",
    title = r"$r_{\mathrm{DNN}} / r_{\mathrm{FEA}}$"
)