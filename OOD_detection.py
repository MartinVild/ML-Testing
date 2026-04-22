"""
OOD_detection.py
Evaluates and compares 7 out-of-distribution detection methods for the steel
connection resistance prediction ensemble.

Group A (training data required): Ensemble CV, MC Dropout std, Mahalanobis,
                                   Isolation Forest, k-NN Distance
Group B (model checkpoint only):  MC Dropout CV, Input Gradient Norm
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from scipy.stats import gaussian_kde, pearsonr, spearmanr

from Functions import (
    build_regression_model, descale_data,
    remove_sparse_bins, RelativeSquaredError,
)

PLOTS_DIR        = "Plots"
ENSEMBLE_PATH    = "evaluation_ensemble.pth"
MC_DROPOUT_PATH  = "evaluation_mcdropout.pth"
SINGLE_MDL_PATH  = "evaluation_model.pth"
N_MC_PASSES      = 50
DROPOUT_P        = 0.1
OOD_MARGIN_LOW   = 0.20
OOD_MARGIN_HIGH  = 0.40

os.makedirs(PLOTS_DIR, exist_ok=True)


# ── MC Dropout model (not in Functions.py per spec) ──────────────────
def build_mc_dropout_model(num_features, widest_layer_size=128, num_layers=4, p=DROPOUT_P):
    layers, in_sz, cur_sz = [], num_features, widest_layer_size
    for _ in range(num_layers):
        layers += [nn.Linear(in_sz, cur_sz), nn.GELU(), nn.Dropout(p)]
        in_sz, cur_sz = cur_sz, max(1, cur_sz // 2)
    layers.append(nn.Linear(in_sz, 1))
    return nn.Sequential(*layers)


# ── Inference helpers ─────────────────────────────────────────────────
def ensemble_preds_scaled(models, X_np):
    """Returns (n_models, N) array of predictions in scaled space."""
    X_t = torch.tensor(X_np, dtype=torch.float32)
    out = []
    for m in models:
        m.eval()
        with torch.no_grad():
            out.append(m(X_t).squeeze(-1).numpy())
    return np.array(out)


def mc_passes_scaled(model, X_np, n=N_MC_PASSES):
    """Returns (n, N) array of MC Dropout passes in scaled space."""
    X_t = torch.tensor(X_np, dtype=torch.float32)
    model.train()   # activates Dropout
    out = []
    for _ in range(n):
        with torch.no_grad():
            out.append(model(X_t).squeeze(-1).numpy())
    return np.array(out)


def gradient_norms(model, X_np, batch_size=512):
    """L2 norm of d(output)/d(input) per sample — no torch.no_grad wrapper."""
    model.eval()
    scores = []
    for i in range(0, len(X_np), batch_size):
        X_b = torch.tensor(X_np[i : i + batch_size], dtype=torch.float32)
        x_g = X_b.detach().clone().requires_grad_(True)
        model(x_g).sum().backward()
        scores.append(x_g.grad.detach().norm(dim=1).numpy())
    return np.concatenate(scores)


def plot_kde_or_hist(ax, data, color, label):
    data = np.asarray(data, dtype=float)
    if data.std() < 1e-10 or len(np.unique(data)) < 3:
        ax.hist(data, bins=30, color=color, alpha=0.5, label=label, density=True)
        return
    lo, hi = data.min() - 0.1 * data.std(), data.max() + 0.1 * data.std()
    xs = np.linspace(lo, hi, 300)
    ys = gaussian_kde(data)(xs)
    ax.plot(xs, ys, color=color, linewidth=1.5, label=label)
    ax.fill_between(xs, ys, alpha=0.3, color=color)


# ══════════════════════════════════════════════════════════════════════
# 1. Load Ensemble Checkpoint
# ══════════════════════════════════════════════════════════════════════
print("Loading ensemble checkpoint …")
ckpt          = torch.load(ENSEMBLE_PATH, weights_only=False)
model_states  = ckpt["models"]
input_scaler  = ckpt["input_scaler"]
output_scaler = ckpt["output_scaler"]
options       = ckpt["options"]

assert isinstance(output_scaler, dict) and "max_y" in output_scaler, (
    f"Unexpected output_scaler type: {type(output_scaler)}"
)

USE_OUTPUT_SCALER = options.get("USE_OUTPUT_SCALER", True)
USE_LOG_OUTPUT    = options.get("USE_LOG_OUTPUT", False)
USE_SIMILITUDE    = options.get("USE_SIMILITUDE_SCALER", False)
scaling_factors   = options.get("scaling_factors", None)
widest_layer_size = options.get("widest_layer_size", 128)
num_layers_opt    = options.get("num_layers", 4)

# ══════════════════════════════════════════════════════════════════════
# 2. Load & Filter Training Data
# ══════════════════════════════════════════════════════════════════════
print("Loading and filtering training data …")
df = pd.read_excel("WiTC_dataset.xlsx")
out_col = df.columns[-1]

df, _ = remove_sparse_bins(df, "tf [value]", bins=30, count_threshold=5)
df, _ = remove_sparse_bins(df, "tw [value]", bins=30, count_threshold=5)
df, _ = remove_sparse_bins(df, out_col,       bins=30, count_threshold=5)

X_train_df  = df.iloc[:, :-1].copy()
y_train_raw = df.iloc[:, -1].values.astype(float)
feature_names = list(X_train_df.columns)
num_features  = X_train_df.shape[1]

feat_min = X_train_df.values.min(axis=0)
feat_max = X_train_df.values.max(axis=0)
X_train_scaled = input_scaler.transform(X_train_df.values.astype(float))

# ══════════════════════════════════════════════════════════════════════
# 3. Load Query Data
# ══════════════════════════════════════════════════════════════════════
print("Loading query data …")
df_q         = pd.read_excel("WiTC_dataset2.xlsx", sheet_name="For_prediction")
X_query_df   = df_q.iloc[:, :-1]
y_query_true = df_q.iloc[:, -1].values.astype(float)
X_query_scaled = input_scaler.transform(X_query_df.values.astype(float))

# ══════════════════════════════════════════════════════════════════════
# 4. Generate Synthetic OOD Samples
# ══════════════════════════════════════════════════════════════════════
print("Generating synthetic OOD samples …")
rng          = np.random.default_rng(42)
N_train      = len(X_train_scaled)
N_ood        = N_train          # balanced split → AUPR baseline ≈ 0.5
feat_ranges  = feat_max - feat_min

# Each OOD sample is a copy of a random training point with one feature pushed outside range
X_ood_raw = X_train_df.values[rng.integers(0, N_train, N_ood)].astype(float).copy()
for i in range(N_ood):
    fi     = rng.integers(num_features)
    margin = OOD_MARGIN_LOW + rng.random() * (OOD_MARGIN_HIGH - OOD_MARGIN_LOW)
    if rng.random() < 0.5:
        X_ood_raw[i, fi] = feat_min[fi] - margin * feat_ranges[fi]
    else:
        X_ood_raw[i, fi] = feat_max[fi] + margin * feat_ranges[fi]

X_ood_scaled = input_scaler.transform(X_ood_raw)
X_eval       = np.vstack([X_train_scaled, X_ood_scaled])
y_eval       = np.array([0] * N_train + [1] * N_ood)

# ══════════════════════════════════════════════════════════════════════
# 5. Build Ensemble Models
# ══════════════════════════════════════════════════════════════════════
print("Building ensemble models …")
ensemble_models = []
for state in model_states:
    m = build_regression_model(num_features, widest_layer_size, num_layers_opt)
    m.load_state_dict(state)
    m.eval()
    ensemble_models.append(m)

# ══════════════════════════════════════════════════════════════════════
# 6. Train or Load MC Dropout Model
# ══════════════════════════════════════════════════════════════════════
if os.path.exists(MC_DROPOUT_PATH):
    print(f"Loading MC Dropout model from {MC_DROPOUT_PATH} …")
    mc_ckpt  = torch.load(MC_DROPOUT_PATH, weights_only=False)
    mc_model = build_mc_dropout_model(num_features, widest_layer_size, num_layers_opt)
    mc_model.load_state_dict(mc_ckpt["model"])
else:
    print("Training MC Dropout model (this may take several minutes) …")
    mc_model = build_mc_dropout_model(num_features, widest_layer_size, num_layers_opt)

    max_y    = output_scaler["max_y"]
    y_scaled = (y_train_raw / max_y) * 10.0

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_train_scaled, y_scaled, test_size=0.2, random_state=42
    )
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr.reshape(-1, 1), dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    crit  = RelativeSquaredError()
    opt   = optim.Adam(mc_model.parameters(), lr=0.01)
    sched = optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.9,
        patience=options.get("lr_patience", 20), min_lr=1e-4,
    )

    min_ep    = options.get("min_epochs", 2000)
    max_ep    = options.get("max_epochs", 5000)
    es_pat    = options.get("early_stop_patience", 2000)
    eval_step = options.get("eval_step", 100)
    best_cov  = float("inf")
    es_cnt    = 0

    for epoch in range(max_ep):
        mc_model.train()
        opt.zero_grad()
        loss = crit(mc_model(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()
        sched.step(loss.item())

        if epoch % eval_step == 0:
            mc_model.eval()
            with torch.no_grad():
                yp = mc_model(X_va_t).squeeze(-1).numpy()
            mask = np.abs(y_va) > 1e-8
            ratios = yp[mask] / y_va[mask]
            cov = np.std(ratios) / (np.abs(np.mean(ratios)) + 1e-8)
            print(f"  Epoch {epoch:>5}: loss={loss.item():.5f}  CoV={cov:.4f}")
            if cov < best_cov:
                best_cov = cov
                es_cnt   = 0
            else:
                es_cnt += eval_step

        if epoch >= min_ep and es_cnt >= es_pat:
            print(f"  Early stopping at epoch {epoch}")
            break

    torch.save(
        {"model": mc_model.state_dict(), "input_scaler": input_scaler,
         "output_scaler": output_scaler, "options": options},
        MC_DROPOUT_PATH,
    )
    print(f"  Saved MC Dropout model → {MC_DROPOUT_PATH}")

assert any(isinstance(m, nn.Dropout) for m in mc_model.modules()), (
    "MC Dropout model contains no Dropout layers — check build_mc_dropout_model"
)

# ══════════════════════════════════════════════════════════════════════
# 7. Load Single Model (gradient norm)
# ══════════════════════════════════════════════════════════════════════
print("Loading single model for gradient norm …")
sg_ckpt    = torch.load(SINGLE_MDL_PATH, weights_only=False)
grad_model = build_regression_model(num_features, widest_layer_size, num_layers_opt)
grad_model.load_state_dict(sg_ckpt["model_state_dict"])
grad_model.eval()

# ══════════════════════════════════════════════════════════════════════
# 8. Compute OOD Scores
# ══════════════════════════════════════════════════════════════════════
print("Computing OOD scores on evaluation set …")

preds_eval  = ensemble_preds_scaled(ensemble_models, X_eval)   # (10, N_eval)
passes_eval = mc_passes_scaled(mc_model, X_eval)                # (50, N_eval)

m1_eval = preds_eval.std(axis=0) / (np.abs(preds_eval.mean(axis=0)) + 1e-8)
m2_eval = passes_eval.std(axis=0)
m6_eval = passes_eval.std(axis=0) / (np.abs(passes_eval.mean(axis=0)) + 1e-8)

# Mahalanobis
mu      = X_train_scaled.mean(axis=0)
cov_mat = np.cov(X_train_scaled.T)
inv_cov = np.linalg.pinv(cov_mat)
m3_eval = np.array([
    float(np.sqrt(np.maximum(0.0, (x - mu) @ inv_cov @ (x - mu))))
    for x in X_eval
])

# Isolation Forest
iso     = IsolationForest(contamination="auto", random_state=42).fit(X_train_scaled)
m4_eval = -iso.decision_function(X_eval)

# k-NN Distance
nn5      = NearestNeighbors(n_neighbors=5).fit(X_train_scaled)
dists, _ = nn5.kneighbors(X_eval)
m5_eval  = dists.mean(axis=1)

# Input Gradient Norm
m7_eval  = gradient_norms(grad_model, X_eval)

# Query set (for plots 3 & 4) — ensemble CV and Mahalanobis needed
print("Computing OOD scores on query set …")
preds_query = ensemble_preds_scaled(ensemble_models, X_query_scaled)   # (10, N_q)
m1_query    = preds_query.std(axis=0) / (np.abs(preds_query.mean(axis=0)) + 1e-8)
m3_query    = np.array([
    float(np.sqrt(np.maximum(0.0, (x - mu) @ inv_cov @ (x - mu))))
    for x in X_query_scaled
])

# ══════════════════════════════════════════════════════════════════════
# 9. AUROC / AUPR
# ══════════════════════════════════════════════════════════════════════
METHOD_NAMES  = [
    "Ensemble CV",
    "MC Dropout std",
    "Mahalanobis",
    "Isolation Forest",
    "k-NN Distance",
    "MC Dropout CV",
    "Input Grad Norm",
]
METHOD_GROUPS = ["A", "A", "A", "A", "A", "B", "B"]
EVAL_SCORES   = [m1_eval, m2_eval, m3_eval, m4_eval, m5_eval, m6_eval, m7_eval]

results = {}
for name, grp, scores in zip(METHOD_NAMES, METHOD_GROUPS, EVAL_SCORES):
    results[name] = {
        "group":    grp,
        "auroc":    roc_auc_score(y_eval, scores),
        "aupr":     average_precision_score(y_eval, scores),
        "mean_in":  scores[:N_train].mean(),
        "mean_ood": scores[N_train:].mean(),
        "scores":   scores,
    }

# ── Combined OR gate (Ensemble CV + Mahalanobis) ──────────────────────
PERCENTILE    = 90
threshold_ens = np.percentile(m1_eval[:N_train], PERCENTILE)
threshold_mah = np.percentile(m3_eval[:N_train], PERCENTILE)

FEATURE_MARGIN = 0.05   # 5% of each feature's training range
lower_soft = feat_min - FEATURE_MARGIN * feat_ranges   # shape (9,)
upper_soft = feat_max + FEATURE_MARGIN * feat_ranges   # shape (9,)

ood_or = ((m1_eval > threshold_ens) | (m3_eval > threshold_mah)).astype(float)
results["Ensemble+Mahal (OR)"] = {
    "group":    "A",
    "auroc":    roc_auc_score(y_eval, ood_or),
    "aupr":     average_precision_score(y_eval, ood_or),
    "mean_in":  ood_or[:N_train].mean(),
    "mean_ood": ood_or[N_train:].mean(),
    "scores":   ood_or,
}

# ══════════════════════════════════════════════════════════════════════
# 10. Summary Table + CSV
# ══════════════════════════════════════════════════════════════════════
SEP = "─" * 84
print(f"\n{SEP}")
print(f"{'Method':<22} | {'Grp':>3} | {'AUROC':>6} | {'AUPR':>6} | "
      f"{'Mean in-dist':>12} | {'Mean OOD':>9}")
print(SEP)
for name, r in results.items():
    print(f"{name:<22} | {r['group']:>3} | {r['auroc']:>6.4f} | {r['aupr']:>6.4f} | "
          f"{r['mean_in']:>12.4f} | {r['mean_ood']:>9.4f}")
print(SEP)
print("Note: AUPR random baseline ≈ 0.50 (balanced 50/50 classes). "
      "AUROC is the primary metric.\n")

pd.DataFrame([
    {"Method": n, "Group": r["group"], "AUROC": r["auroc"], "AUPR": r["aupr"],
     "Mean_in_dist": r["mean_in"], "Mean_OOD": r["mean_ood"]}
    for n, r in results.items()
]).to_csv(os.path.join(PLOTS_DIR, "OOD_summary.csv"), index=False)

# Feature-space margin detector for query inputs
X_query_raw     = X_query_df.values.astype(float)
below           = X_query_raw < lower_soft[np.newaxis, :]   # shape (N_query, 9)
above           = X_query_raw > upper_soft[np.newaxis, :]   # shape (N_query, 9)
any_violation   = below | above                              # shape (N_query, 9)
ood_margin_flag = any_violation.any(axis=1)                  # shape (N_query,)

N_query = len(X_query_raw)
n_ok    = int((~ood_margin_flag).sum())
n_warn  = int(ood_margin_flag.sum())

print(f"\nFeature-space margin detector  (FEATURE_MARGIN = 5.0%)")
print("Lower bounds: feat_min - 5% * range")
print("Upper bounds: feat_max + 5% * range")
print("-" * 100)
for i in range(N_query):
    if ood_margin_flag[i]:
        print(f"Sample {i:>3} | WARNING — feature(s) outside ±5% margin")
        for fi in range(len(feature_names)):
            if any_violation[i, fi]:
                print(f"             {feature_names[fi]}: value={X_query_raw[i, fi]:.4f}  "
                      f"allowed=[{lower_soft[fi]:.4f}, {upper_soft[fi]:.4f}]")
    else:
        print(f"Sample {i:>3} | OK")

print(f"\nTotal samples:   {N_query}")
print(f"OK:              {n_ok}  ({100*n_ok/N_query:.1f}%)")
print(f"WARNING:         {n_warn}  ({100*n_warn/N_query:.1f}%)")

# Save deployment parameters
np.save("ood_detector.npy", {
    "mu":            mu,
    "inv_cov":       inv_cov,
    "threshold_ens": threshold_ens,
    "threshold_mah": threshold_mah,
    "percentile":    PERCENTILE,
    "lower_soft":    lower_soft,
    "upper_soft":    upper_soft,
    "feat_min":      feat_min,
    "feat_max":      feat_max,
    "feat_ranges":   feat_ranges,
    "feature_names": feature_names,
    "FEATURE_MARGIN": FEATURE_MARGIN,
})
print("OOD deployment parameters saved to ood_detector.npy")

# ══════════════════════════════════════════════════════════════════════
# PLOT 1: AUROC / AUPR Bar Chart
# ══════════════════════════════════════════════════════════════════════
print("Saving OOD_AUROC_comparison.pdf …")
sorted_names          = sorted(results, key=lambda k: results[k]["auroc"], reverse=True)
grp_color             = {"A": "steelblue", "B": "darkorange"}
method_color_override = {"Ensemble+Mahal (OR)": "seagreen"}

fig, ax = plt.subplots(figsize=(14, 5))
x_pos = np.arange(len(sorted_names))
bw    = 0.35

for i, name in enumerate(sorted_names):
    r = results[name]
    c = method_color_override.get(name, grp_color[r["group"]])
    ax.bar(x_pos[i] - bw / 2, r["auroc"], bw, color=c)
    ax.bar(x_pos[i] + bw / 2, r["aupr"],  bw, color=c, hatch="//", alpha=0.7)

handles = [
    plt.Rectangle((0, 0), 1, 1, color="steelblue",  label="Group A — AUROC"),
    plt.Rectangle((0, 0), 1, 1, color="darkorange",  label="Group B — AUROC"),
    plt.Rectangle((0, 0), 1, 1, color="seagreen",    label="Combined (OR) — AUROC"),
    plt.Rectangle((0, 0), 1, 1, color="grey", hatch="//", alpha=0.7,
                  label="AUPR (hatched)"),
]
ax.legend(handles=handles, fontsize=9)
ax.set_xticks(x_pos)
ax.set_xticklabels(sorted_names, rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Score")
ax.set_ylim(0, 1.07)
ax.set_title("OOD Detection: AUROC & AUPR Comparison")
ax.axhline(0.5, linestyle="--", color="grey", linewidth=0.8, alpha=0.6)
ax.grid(True, axis="y", alpha=0.4)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "OOD_AUROC_comparison.pdf"), dpi=300)
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════
# PLOT 2: Score Distributions (KDE / histogram per method)
# ══════════════════════════════════════════════════════════════════════
print("Saving OOD_score_distributions.pdf …")
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
flat = axes.flatten()

for i, (name, grp, scores) in enumerate(zip(METHOD_NAMES, METHOD_GROUPS, EVAL_SCORES)):
    ax = flat[i]
    plot_kde_or_hist(ax, scores[:N_train], color="steelblue", label="In-dist")
    plot_kde_or_hist(ax, scores[N_train:], color="tomato",    label="OOD")
    ax.set_title(f"{name}  [Grp {grp}]\nAUROC = {results[name]['auroc']:.3f}", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Score", fontsize=8)

ax     = flat[7]
or_sc  = results["Ensemble+Mahal (OR)"]["scores"]
or_auc = results["Ensemble+Mahal (OR)"]["auroc"]
bw_or  = 0.35
for offset, slc, color, label in [
    (-bw_or / 2, or_sc[:N_train], "steelblue", "In-dist"),
    (+bw_or / 2, or_sc[N_train:], "tomato",    "OOD"),
]:
    counts = np.array([np.sum(slc == 0.0), np.sum(slc == 1.0)])
    ax.bar([0 + offset, 1 + offset], counts, bw_or, color=color, alpha=0.7, label=label)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Not flagged (0)", "Flagged (1)"], fontsize=8)
ax.set_title(f"Ensemble+Mahal OR  [Grp A]\nAUROC = {or_auc:.3f}", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True, axis="y", alpha=0.3)
ax.set_xlabel("OR gate output", fontsize=8)
ax.set_ylabel("Count", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "OOD_score_distributions.pdf"), dpi=300)
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Feature Scatter — Query Inputs vs Training Range
# ══════════════════════════════════════════════════════════════════════
print("Saving OOD_feature_scatter.pdf …")
vmin, vmax = m1_query.min(), m1_query.max()
fig, axes  = plt.subplots(3, 3, figsize=(15, 10))
flat       = axes.flatten()
sc_ref     = None

for fi, fname in enumerate(feature_names):
    ax        = flat[fi]
    feat_vals = X_query_df.values[:, fi].astype(float)
    sc_ref    = ax.scatter(
        np.arange(len(feat_vals)), feat_vals,
        c=m1_query, cmap="viridis", vmin=vmin, vmax=vmax, s=30, zorder=3,
    )
    ax.axhline(feat_min[fi], linestyle="--", color="crimson",     linewidth=1.2,
               label="Train min")
    ax.axhline(feat_max[fi], linestyle="--", color="forestgreen", linewidth=1.2,
               label="Train max")
    ax.set_title(fname, fontsize=9)
    ax.set_xlabel("Sample index", fontsize=8)
    ax.grid(True, alpha=0.3)
    if fi == 0:
        ax.legend(fontsize=7)

fig.suptitle("Query Inputs vs Training Range  (colour = Ensemble CV uncertainty)",
             fontsize=11, y=0.98)
fig.tight_layout(rect=[0, 0, 0.93, 0.95])
cax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
fig.colorbar(sc_ref, cax=cax, label="Ensemble CV")
fig.savefig(os.path.join(PLOTS_DIR, "OOD_feature_scatter.pdf"), dpi=300,
            bbox_inches="tight")
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════
# PLOT 4: Calibration — Uncertainty vs Prediction Error
# ══════════════════════════════════════════════════════════════════════
print("Saving OOD_calibration.pdf …")
y_pred_physical = descale_data(
    _output_scaler=output_scaler,
    y_pred=preds_query.mean(axis=0),
    use_output_scaler=USE_OUTPUT_SCALER,
    use_log_output=USE_LOG_OUTPUT,
    use_similitude_scaling=USE_SIMILITUDE,
    scaling_factors=scaling_factors,
    reference_length=200.0,
    X_original=X_query_df,
)
abs_error = np.abs(y_pred_physical - y_query_true)

pr,      _ = pearsonr(m1_query,  abs_error)
spr,     _ = spearmanr(m1_query, abs_error)
pr_mah,  _ = pearsonr(m3_query,  abs_error)
spr_mah, _ = spearmanr(m3_query, abs_error)

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(m1_query, abs_error, color="steelblue",  s=40, alpha=0.7,
           label=f"Ensemble CV:  r={pr:.3f}, ρ={spr:.3f}")
ax.scatter(m3_query, abs_error, color="darkorange", s=40, alpha=0.7,
           label=f"Mahalanobis:  r={pr_mah:.3f}, ρ={spr_mah:.3f}")
ax.set_xlabel("OOD Score")
ax.set_ylabel("Absolute prediction error")
ax.set_title("Calibration: OOD Score vs Prediction Error")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "OOD_calibration.pdf"), dpi=300)
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════
# PLOT 5: Feature-space margin violations per query sample
# ══════════════════════════════════════════════════════════════════════
print("Saving OOD_margin_violations.pdf …")
fig, axes = plt.subplots(3, 3, figsize=(15, 10))
flat = axes.flatten()

for fi, fname in enumerate(feature_names):
    ax        = flat[fi]
    vals      = X_query_raw[:, fi]
    colors    = np.where(any_violation[:, fi], "red", "green")
    ax.scatter(np.arange(N_query), vals, c=colors, s=30, zorder=3)
    ax.axhline(feat_min[fi], linestyle="-",  color="blue",   linewidth=1.2)
    ax.axhline(feat_max[fi], linestyle="-",  color="blue",   linewidth=1.2)
    ax.axhline(lower_soft[fi], linestyle="--", color="orange", linewidth=1.2)
    ax.axhline(upper_soft[fi], linestyle="--", color="orange", linewidth=1.2)
    ax.set_title(fname, fontsize=9)
    ax.set_xlabel("Sample index", fontsize=8)
    ax.grid(True, alpha=0.3)
    if fi == 0:
        from matplotlib.lines import Line2D
        legend_handles = [
            Line2D([0], [0], color="blue",   linewidth=1.5, label="Train min/max"),
            Line2D([0], [0], color="orange", linewidth=1.5, linestyle="--", label="±5% margin"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="green", markersize=7, label="OK"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="red",   markersize=7, label="Violation"),
        ]
        ax.legend(handles=legend_handles, fontsize=7)

fig.suptitle("Feature-space OOD margin violations  (FEATURE_MARGIN=5%)", fontsize=11, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(PLOTS_DIR, "OOD_margin_violations.pdf"), dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\nAll outputs saved to {PLOTS_DIR}/")
print("OOD detection complete.")
