import pandas as pd
import statistics as st
import math
import numpy as np
import os
import matplotlib.pyplot as plt
import scipy.stats as stats


def load_data_from_excel(filepath: str = "Reliability.xlsx"):
    """
    Reads Excel and returns each column as a dictionary keyed by row index or mysql_key.
    Expects columns: mysql_key, Experiment, Measured, Nominal, Mean
    """
    df = pd.read_excel(filepath)

    # Optional: verify columns exist
    required_cols = ["mysql_key", "Experiment", "Measured", "Nominal", "Mean"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Convert each column to a dictionary keyed by mysql_key
    mysql_keys = df["mysql_key"].tolist()
    experiment_dict = dict(zip(mysql_keys, df["Experiment"]))
    measured_dict = dict(zip(mysql_keys, df["Measured"]))
    nominal_dict = dict(zip(mysql_keys, df["Nominal"]))
    mean_dict = dict(zip(mysql_keys, df["Mean"]))

    return {
        "mysql_key": mysql_keys,
        "Experiment": experiment_dict,
        "Measured": measured_dict,
        "Nominal": nominal_dict,
        "Mean": mean_dict
    }


def compute_statistics(data_dicts):
    keys = data_dicts["mysql_key"]

    # Precompute b
    x = np.array([data_dicts["Measured"][k] for k in keys])
    y = np.array([data_dicts["Experiment"][k] for k in keys])
    b_i = y / x
    b = np.mean(b_i)

    # Per-specimen statistics
    specimen_stats = {}
    delta_i_values = []

    for k in keys:
        exp = data_dicts["Experiment"][k]
        meas = data_dicts["Measured"][k]
        d_i = abs(exp) / (b * meas)
        delta_i = math.log(d_i)
        delta_i_values.append(delta_i)

        specimen_stats[k] = {
            "Re": abs(exp),
            "Rt": meas,
            "delta_i": delta_i
        }

    # Global statistics
    s_delta_sq = st.variance(delta_i_values) if len(delta_i_values) > 1 else 0.0
    V_delta = math.sqrt(math.exp(s_delta_sq) - 1)
    V_r = math.sqrt(0.07**2 + V_delta**2)
    Q_rt = math.sqrt(math.log(0.07**2 + 1))
    Q_delta = math.sqrt(math.log(V_delta**2 + 1))
    Q = math.sqrt(math.log(V_r**2 + 1))

    # r_d_i and gamma_M_i per specimen
    k_d_inf = 3.04
    gamma_M_sum = 0.0
    for k in keys:
        avg = data_dicts["Mean"][k]
        nominal = data_dicts["Nominal"][k]
        r_d_i = abs(b * avg) * math.exp(-k_d_inf * Q - 0.5 * Q**2)
        gamma_M_i = abs(nominal) / r_d_i
        specimen_stats[k]["r_d_i"] = r_d_i
        specimen_stats[k]["gamma_M_i"] = gamma_M_i
        gamma_M_sum += gamma_M_i

    gamma_M = gamma_M_sum / len(keys)

    # Acceptance limit
    if V_r < 0.04:
        acceptance_limit = 1.03
    elif V_r < 0.2:
        acceptance_limit = 1.03 + 0.75 * (V_r - 0.04)
    else:
        acceptance_limit = 1.15

    global_stats = {
        "b": b,
        "s_delta_sq": s_delta_sq,
        "V_delta": V_delta,
        "V_r": V_r,
        "Q_rt": Q_rt,
        "Q_delta": Q_delta,
        "Q": Q,
        "gamma_M": gamma_M,
        "acceptance_limit": acceptance_limit
    }

    return specimen_stats, global_stats

def delete_sample_for_tail_fitting(data_dicts):
    """
    Remove the sample with the highest Experiment / Measured ratio.
    
    Args:
        data_dicts: Dictionary containing 'mysql_key' list and corresponding column dictionaries.
    
    Returns:
        New dictionary with the selected sample removed.
    """
    # Compute Experiment / Measured ratio and find the key with the maximum
    max_key = max(
        data_dicts["Measured"],
        key=lambda k: data_dicts["Experiment"][k] / data_dicts["Measured"][k]
    )

    # Build new dictionaries without this key
    new_dicts = {}
    new_dicts["mysql_key"] = [k for k in data_dicts["mysql_key"] if k != max_key]
    
    for col in ["Experiment", "Measured", "Nominal", "Mean"]:
        new_dicts[col] = {k: v for k, v in data_dicts[col].items() if k != max_key}

    return new_dicts


def plot_experiment_vs_measured(filename, global_stats, data_dicts, title="Experimental vs Measured"):
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    output_folder = "Plots"
    os.makedirs(output_folder, exist_ok=True)
    full_path = os.path.join(output_folder, filename)
    
    keys = data_dicts["mysql_key"]
    x = np.array([data_dicts["Measured"][k] for k in keys], dtype=float)
    y = np.array([data_dicts["Experiment"][k] for k in keys], dtype=float)

    b = global_stats['b']
    V_delta = global_stats['V_delta']
    n = len(keys)

    min_val = min(np.min(x), np.min(y))
    max_val = max(np.max(x), np.max(y))
    line_x = np.linspace(min_val, max_val, 100)

    legend_label = (
        f"Experimental vs Measured\n"
        f"$n$={n}\n"
        f"$b$={b:.3f}\n"
        f"$V_\\delta$={V_delta:.3f}"
    )

    fig, ax = plt.subplots(figsize=(5,5))
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color('gray')

    ax.plot(x, y, 'o', color='blue', label=legend_label)
    ax.plot(line_x, line_x, 'k--', label=r'45$^\circ$ line')
    ax.plot(line_x, 1.1*line_x, 'r--')
    ax.plot(line_x, 0.9*line_x, 'r--', label=r'+/-10$\%$ error')

    ax.set_xlabel("Measured [kN]")
    ax.set_ylabel("Experimental [kN]")
    ax.axis('square')
    ax.grid(True, linestyle='--', dashes=(10,5))
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(full_path, format='pdf')
    plt.close(fig)  # Close figure to free memory


def qqplot_experiment_vs_measured(
    filename,
    global_stats_untrimmed,
    data_dicts_untrimmed,
    global_stats_trimmed=None,
    data_dicts_trimmed=None,
    title="QQ-plot: Experimental / Measured"
):
    """
    QQ-plot of Experimental / Measured ratios against the normal distribution.
    Can plot both untrimmed and trimmed datasets with distinct colors.
    """
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    output_folder = "Plots"
    os.makedirs(output_folder, exist_ok=True)
    full_path = os.path.join(output_folder, filename)

    fig, ax = plt.subplots(figsize=(6, 6))

    def plot_qq_manual(data_dicts, color, label):
        keys = data_dicts["mysql_key"]
        x = np.array([data_dicts["Measured"][k] for k in keys], dtype=float)
        y = np.array([data_dicts["Experiment"][k] for k in keys], dtype=float)
        ratios = y / x
        # Correct unpacking
        (osm, osr), _ = stats.probplot(ratios, dist="norm")
        ax.plot(osm, osr, 'o', color=color, label=label)

    # Plot untrimmed
    b_un = global_stats_untrimmed['b']
    V_delta_un = global_stats_untrimmed['V_delta']
    n_un = len(data_dicts_untrimmed["mysql_key"])
    legend_label_un = (
        f"Untrimmed\n$n$={n_un}\n$b$={b_un:.3f}\n$V_\\delta$={V_delta_un:.3f}"
    )
    plot_qq_manual(data_dicts_untrimmed, color='blue', label=legend_label_un)

    # Plot trimmed
    if data_dicts_trimmed is not None and global_stats_trimmed is not None:
        b_tr = global_stats_trimmed['b']
        V_delta_tr = global_stats_trimmed['V_delta']
        n_tr = len(data_dicts_trimmed["mysql_key"])
        legend_label_tr = (
            f"Trimmed\n$n$={n_tr}\n$b$={b_tr:.3f}\n$V_\\delta$={V_delta_tr:.3f}"
        )
        plot_qq_manual(data_dicts_trimmed, color='red', label=legend_label_tr)

    ax.set_title(title)
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Ordered ratios")
    ax.grid(True, linestyle='--', dashes=(5, 3))
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(full_path, format='pdf')
    plt.close(fig)