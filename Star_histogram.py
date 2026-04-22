# Read Excel, extract required columns, compute min/mean/max,
# and save radar charts and stats to disk (no interactive display).

import argparse
import os
import sys
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQ_COLS = ["Depth/Width", "tw/tf", "r/tf", "tf/Depth"]

def _normalize_header(s):
    """
    Normalize a column header for matching:
    - strip spaces
    - collapse internal whitespace to single space
    - lowercase
    - unify separators: remove spaces around '/', keep '/'
    """
    s = str(s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = s.lower()
    # Remove spaces around slash
    s = re.sub(r"\s*/\s*", "/", s)
    return s

def _build_header_map(df):
    """
    Build a dict mapping normalized header -> original header.
    If duplicates normalize to same key, last one wins (unlikely here).
    """
    return {_normalize_header(c): c for c in df.columns}

def _ensure_required_columns(df, required=REQ_COLS):
    """
    Try to select and order the required columns from df.
    Matching is case-insensitive and tolerant to whitespace around '/'.
    Raises KeyError if any are missing.
    """
    header_map = _build_header_map(df)
    selected = []
    missing = []
    for req in required:
        key = _normalize_header(req)
        if key in header_map:
            selected.append(header_map[key])
        else:
            missing.append(req)
    if missing:
        msg = (
            "Required columns not found: " + ", ".join(missing)
            + "\nAvailable columns: " + ", ".join(map(str, df.columns))
        )
        raise KeyError(msg)
    return df[selected]

def read_excel_columns(path, sheet=None, cols=REQ_COLS):
    """
    Read required columns from an Excel workbook.
    - path: path to .xlsx
    - sheet: sheet name or index. If None, defaults to first sheet (index 0).
             If user accidentally provides None or an invalid value that causes
             a dict of DataFrames, this function will try to pick a sheet that
             contains all required columns.
    Returns a cleaned numeric DataFrame with just the requested columns.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Excel file not found: {path}")

    # Default to first sheet if not provided
    sheet_name = 0 if sheet is None else sheet

    df_or_dict = pd.read_excel(path, sheet_name=sheet_name)

    # If a dict slipped through (e.g., user passed sheet_name=None),
    # try to find a sheet with all required columns.
    if isinstance(df_or_dict, dict):
        candidates = []
        for sh_name, df in df_or_dict.items():
            try:
                _ensure_required_columns(df, cols)
                candidates.append(sh_name)
            except Exception:
                pass
        if len(candidates) == 0:
            # Fall back to the first sheet in the dict
            first_name = next(iter(df_or_dict))
            df = df_or_dict[first_name]
            # Will raise a clear error below if columns are missing
        else:
            # Prefer the first candidate that matches
            df = df_or_dict[candidates[0]]
    else:
        df = df_or_dict

    # Normalize basic whitespace of headers
    df.columns = [str(c).strip() for c in df.columns]

    # Select and order required columns with tolerant matching
    df = _ensure_required_columns(df, cols)

    # Coerce to numeric and drop rows with NaNs in required fields
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="any")
    if df.shape[0] == 0:
        raise ValueError("No valid numeric rows found after cleaning.")
    return df

def compute_stats(df):
    """
    Compute per-column min, mean, max.
    Returns a DataFrame with index ['min','mean','max'].
    """
    stats = pd.DataFrame(
        data=[df.min(axis=0).to_numpy(),
              df.mean(axis=0).to_numpy(),
              df.max(axis=0).to_numpy()],
        index=["min", "mean", "max"],
        columns=list(df.columns),
    )
    return stats

def minmax_normalize(df):
    """
    Column-wise min-max normalization to [0, 1].
    Returns: df_norm, mins, maxs
    """
    mins = df.min(axis=0)
    maxs = df.max(axis=0)
    rng = (maxs - mins).replace(0, np.nan)
    norm = (df - mins) / rng
    norm = norm.fillna(0.0)
    return norm, mins, maxs

def radar_min_max_mean(df, categories=None, rlim=None, title=None,
                       band_color="#1f77b4", mean_color="#d62728",
                       ticklabels=None):  # <-- added ticklabels

    """
    Build a Matplotlib figure and axes for a radar chart with:
    - shaded min-max band
    - mean polyline with markers
    Returns fig, ax. The caller is responsible for saving and closing.
    """
    if categories is None:
        categories = list(df.columns)
    arr = df[categories].to_numpy()

    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    means = arr.mean(axis=0)

    n = len(categories)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

    def close_loop(a):
        return np.concatenate([a, a[:1]])

    ang_c = close_loop(angles)
    mins_c = close_loop(mins)
    maxs_c = close_loop(maxs)
    means_c = close_loop(means)

    fig, ax = plt.subplots(subplot_kw=dict(polar=True), figsize=(4, 4))

    if rlim is None:
        rmin = 0.0 if float(mins.min()) >= 0.0 else float(mins.min())
        rmax = float(maxs.max()) * 1.05
    else:
        rmin, rmax = rlim
    ax.set_rlim(rmin, rmax)

    ax.set_xticks(angles)
    labels = ticklabels if ticklabels is not None else categories
    if labels is not None and len(labels) != len(categories):
        raise ValueError("ticklabels length must match categories length")
    ax.set_xticklabels(labels, fontsize=10)



    ax.grid(True, linewidth=0.6, alpha=0.5)

    ax.plot(ang_c, maxs_c, color=band_color, lw=0.8, alpha=0.9)
    ax.plot(ang_c, mins_c, color=band_color, lw=0.8, alpha=0.9)
    ax.fill_between(ang_c, mins_c, maxs_c, color=band_color, alpha=0.20, label="min-max")
    ax.plot(ang_c, means_c, color=mean_color, lw=2.0, marker="o", ms=3, label="mean")

    if title:
        ax.set_title(title, y=1.10)
    ax.legend(loc="upper right", bbox_to_anchor=(1.18, 1.10))
    fig.tight_layout()
    return fig, ax

def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)

def main():
    parser = argparse.ArgumentParser(
        description="Read Excel, compute min/mean/max, and save radar chart and stats."
    )
    parser.add_argument("--file", default="Cross-sections.xlsx",
                        help="Path to the Excel workbook (.xlsx). Default: Cross-sections.xlsx")
    parser.add_argument("--sheet", default=None,
                        help="Sheet name or index. Default: first sheet (0). "
                             "Examples: --sheet Sheet1 or --sheet 0")
    parser.add_argument("--outdir", default="out",
                        help="Output directory for figures and stats. Default: out")
    parser.add_argument("--format", default="pdf", choices=["pdf", "png"],
                        help="Figure format for saving. Default: pdf")
    parser.add_argument("--normalized", action="store_true",
                        help="If set, also save a normalized [0,1] radar.")
    args = parser.parse_args()

    # Convert numeric-looking sheet argument to int index
    sheet = None
    if args.sheet is None:
        sheet = 0
    else:
        try:
            sheet = int(args.sheet)
        except ValueError:
            sheet = args.sheet  # keep as string

    try:
        df = read_excel_columns(args.file, sheet=sheet, cols=REQ_COLS)
    except Exception as e:
        print(f"Error while reading input: {e}", file=sys.stderr)
        sys.exit(1)

    stats = compute_stats(df)
    print("\nPer-metric statistics (rows: min, mean, max):\n")
    with pd.option_context("display.float_format", "{:0.6g}".format):
        print(stats)

    ensure_outdir(args.outdir)
    stats_path = os.path.join(args.outdir, "stats.csv")
    stats.to_csv(stats_path, index=True)
    print(f"\nSaved stats to: {stats_path}")

    my_labels = [r"$b/h$", r"$t_w/t_f$", r"$r/t_f$", r"$t_f/h$"]

    # Save radar on raw scales
    
    fig_raw, ax_raw = radar_min_max_mean(df, categories=REQ_COLS, ticklabels=my_labels)
    raw_path = os.path.join(args.outdir, f"radar_raw.{args.format}")
    fig_raw.savefig(raw_path, dpi=300, bbox_inches="tight")
    plt.close(fig_raw)
    print(f"Saved radar (raw) to: {raw_path}")

    # Optional normalized radar
    if args.normalized:
        df_norm, mins, maxs = minmax_normalize(df)
        fig_norm, ax_norm = radar_min_max_mean(df_norm, categories=REQ_COLS, rlim=(0.0, 1.0), ticklabels=my_labels)
        ax_norm.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_norm.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=9)
        norm_path = os.path.join(args.outdir, f"radar_normalized.{args.format}")
        fig_norm.savefig(norm_path, dpi=300, bbox_inches="tight")
        plt.close(fig_norm)
        print(f"Saved radar (normalized) to: {norm_path}")

    print("\nDone.")

if __name__ == "__main__":
    main()
