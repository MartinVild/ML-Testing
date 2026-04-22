import pickle
import os
import shap
from shap.plots._waterfall import waterfall_legacy
import matplotlib.pyplot as plt

# --- Load SHAP analysis data ---
with open("shap_analysis.pkl", "rb") as f:
    data = pickle.load(f)

shap_values_scaled = data["shap_values_scaled"]
shap_values_descaled = data["shap_values_descaled"]
X_scaled_df = data["X_scaled_df"]
X_descaled_df = data["X_descaled_df"]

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

# --- Rounding for force plot features ---
rounding_map = {
    "Beam depth [mm]": 0,
    "Beam width [mm]": 0,
    "Flange thickness [mm]": 1,
    "Web thickness [mm]": 1,
    "Fillet radius [mm]": 1,
    r"Relative end distance $x$ [-]": 3,
    r"Relative plate width $a$ [-]": 3,
    r"$f_{y}$ [MPa]": 0,
    r"$\varepsilon_{lim}$ [-]": 3,
    r"$F_{pl,Rd}$ [kN]": 1,
    r"$F_{cr}$ [kN]": 1,
    r"$\alpha_{cr}$ [-]": 3
}

os.makedirs("Plots", exist_ok=True)
sample_number = 28

def save_shap_plots(X_df, shap_values_obj, prefix, round_force=False):
    """Save SHAP plots for a given DataFrame and SHAP values."""
    
    X_df_named = X_df.rename(columns=name_map)
    
    # --- Waterfall plot (single sample) ---
    plt.figure(figsize=(6,4))
    features_for_waterfall = X_df_named.iloc[sample_number] if round_force else X_df.iloc[sample_number]
    feature_names = X_df_named.columns if round_force else X_df.columns
    waterfall_legacy(
        shap_values_obj.base_values[sample_number],
        shap_values_obj.values[sample_number],
        features=features_for_waterfall,
        feature_names=feature_names,
        show=False
    )
    plt.savefig(f"Plots/{prefix}_waterfall_sample{sample_number}.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    
    # --- Summary plot ---
    plt.figure(figsize=(6,4))
    shap.summary_plot(shap_values_obj, X_df_named, show=False)
    plt.gca().set_xlabel("SHAP value (impact)")
    plt.savefig(f"Plots/{prefix}_summary.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    
    # --- Bar plot ---
    plt.figure(figsize=(6,4))
    shap.summary_plot(shap_values_obj, X_df_named, plot_type="bar", show=False)
    plt.gca().set_xlabel("Mean |SHAP| (avg. impact)")
    plt.savefig(f"Plots/{prefix}_bar.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    
    # --- Force plot (single sample) ---
    if round_force:
        X_df_rounded = X_df_named.copy()
        for col, prec in rounding_map.items():
            if col in X_df_rounded.columns:
                X_df_rounded[col] = X_df_rounded[col].round(prec)
        features_for_force = X_df_rounded.iloc[sample_number]

        force_sample = shap.plots.force(
            shap_values_obj.base_values[sample_number],
            shap_values_obj.values[sample_number],
            features_for_force,
            matplotlib=True,
            show=False
        )
        plt.savefig(f"Plots/{prefix}_force_sample{sample_number}.pdf", dpi=300, bbox_inches="tight")
        plt.close()

    # --- Force plot for first 100 samples (HTML) ---
    subset = X_df_named.iloc[:166] if round_force else X_df.iloc[:166]
    force_subset = shap.plots.force(
        shap_values_obj.base_values[:166],
        shap_values_obj.values[:166],
        subset
    )
    shap.save_html(f"Plots/{prefix}_force_first100.html", force_subset)
    
    # --- Scatter plots for selected features with cross-coloring ---
    feature_map = {"tf": 2, "tw": 3}  # column indices in X_df
    color_map = {"tf": 3, "tw": 2}    # which feature to color by

    for fname, idx in feature_map.items():
        color_idx = color_map[fname]
        plt.figure(figsize=(6,4))
        plt.scatter(
            X_df.iloc[:, idx],               # horizontal: feature in physical units
            shap_values_obj.values[:, idx],  # vertical: SHAP values
            c=X_df.iloc[:, color_idx],       # color by paired feature
            cmap="coolwarm",
            alpha=0.7
        )
        plt.xlabel(X_df_named.columns[idx])
        plt.ylabel("SHAP value (impact)")
        plt.colorbar(label=X_df_named.columns[color_idx])
        plt.tight_layout()
        plt.savefig(f"Plots/{prefix}_scatter_{fname}.pdf", dpi=300)
        plt.close()

# --- Scaled SHAP plots ---
save_shap_plots(X_scaled_df, shap_values_scaled, "scaled", round_force=False)

# --- Descaled SHAP plots (horizontal axes in physical units) ---
save_shap_plots(X_descaled_df, shap_values_descaled, "descaled", round_force=True)

print("SHAP plots saved in 'Plots' folder.")
