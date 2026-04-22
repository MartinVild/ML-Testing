import pandas as pd
from Reliability_functions import load_data_from_excel, compute_statistics, delete_sample_for_tail_fitting, plot_experiment_vs_measured, qqplot_experiment_vs_measured
import math
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import norm, lognorm
import os

data_dicts = load_data_from_excel("Reliability.xlsx")

specimen_stats, global_stats = compute_statistics(data_dicts)

#print(specimen_stats)
print(global_stats)

plot_experiment_vs_measured('Reliability',global_stats, data_dicts)
#qqplot_experiment_vs_measured('QQ_All', global_stats, data_dicts)

iterations = []

trimmed_data_dicts = data_dicts.copy()

for i in range(35):
    # Exclude one sample with lowest Experiment/Measured ratio (tail fitting)
    trimmed_data_dicts = delete_sample_for_tail_fitting(trimmed_data_dicts)

    print(f"Tail fitting iteration = {i+1}")

    # Recalculate stats on trimmed dataset
    specimen_stats_trimmed, global_stats_trimmed = compute_statistics(trimmed_data_dicts)

    iterations.append(
        {
            "iteration": i+1,
            "gamma_M_new": global_stats_trimmed["gamma_M"],
            "b": global_stats_trimmed["b"],
            "V_delta": global_stats_trimmed["V_delta"],
            "acceptance_limit": global_stats_trimmed["acceptance_limit"],
        }
    )

# Extract iteration numbers and gamma_M values
iteration_nums = [it["iteration"] for it in iterations]
gamma_M_vals = [it["gamma_M_new"] for it in iterations]

# Create figure for gamma_M progression
fig, ax = plt.subplots(figsize=(5,3))
ax.plot(iteration_nums, gamma_M_vals, '-o', color='green', label=r'$\gamma_M$ progression', markersize=3)
ax.set_xlabel("Tail fitting iteration")
ax.set_ylabel(r"$\gamma_M$")
ax.grid(True, linestyle='--', dashes=(5,3))
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig('Plots/gamma_M_tail_fitting.pdf', format='pdf')
plt.close(fig)  # Close figure to free memory

# Final trimmed statistics
specimen_stats_trimmed, global_stats_trimmed = compute_statistics(trimmed_data_dicts)
print(global_stats_trimmed)

plot_experiment_vs_measured('Reliability_Trimmed',global_stats_trimmed, trimmed_data_dicts)
qqplot_experiment_vs_measured('QQ_Trimmed', global_stats, data_dicts, global_stats_trimmed, trimmed_data_dicts)

# Histogram of Experimental/Measured ratios
# Data
keys = data_dicts["mysql_key"]
x = np.array([data_dicts["Measured"][k] for k in keys])
y = np.array([data_dicts["Experiment"][k] for k in keys])
b_i = y / x

# Histogram
plt.figure(figsize=(5,3))
count, bins, _ = plt.hist(
    b_i,
    bins=30,
    color='blue',
    edgecolor='black',
    density=True,   # normalize for PDF overlay
    alpha=0.6
)

# Fit Normal
mu, sigma = norm.fit(b_i)
x_vals = np.linspace(min(b_i), max(b_i), 200)
pdf_norm = norm.pdf(x_vals, mu, sigma)

# Fit Lognormal
shape, loc, scale = lognorm.fit(b_i, floc=0)  # enforce positive
pdf_lognorm = lognorm.pdf(x_vals, shape, loc=loc, scale=scale)

# Plot PDFs
plt.plot(x_vals, pdf_norm, 'r-', lw=2, label=fr'Normal $\mu={mu:.2f}, \sigma={sigma:.2f}$')
plt.plot(x_vals, pdf_lognorm, 'g--', lw=2, label='Lognormal fit')

# Labels
plt.xlabel('Experimental / Measured')
plt.ylabel('Density')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig('Plots/Histogram_with_distributions.pdf', format='pdf')




# Convert dictionaries to DataFrames
df_specimen_stats = pd.DataFrame.from_dict(specimen_stats, orient='index')
df_specimen_stats_trimmed = pd.DataFrame.from_dict(specimen_stats_trimmed, orient='index')

# Save both to the same Excel file in different sheets
with pd.ExcelWriter("specimen_stats.xlsx", engine='openpyxl') as writer:
    df_specimen_stats.to_excel(writer, sheet_name='All', index=True)
    df_specimen_stats_trimmed.to_excel(writer, sheet_name='Trimmed', index=True)