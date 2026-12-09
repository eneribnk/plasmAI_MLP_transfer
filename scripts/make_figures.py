import os
import sys
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from plasmai_tl.data import load_dataset_registry, load_raw_dataset

# Granular, distinct styling per (strategy, source) pair
CURVE_STYLES = {
    # S0: Scratch Baseline
    ("S0", "None"): {
        "color": "#0f172a",       # Slate Black
        "linestyle": "-",
        "marker": "o",
        "label": "S0: Scratch Baseline"
    },
    # Transfer from Ar
    ("S1", "Ar"): {
        "color": "#2563eb",       # Royal Blue
        "linestyle": "-",
        "marker": "s",
        "label": "S1: Full FT (Ar → {tgt})"
    },
    ("S2", "Ar"): {
        "color": "#0284c7",       # Sky Blue
        "linestyle": "--",
        "marker": "^",
        "label": "S2: Frozen All (Ar → {tgt})"
    },
    ("S2_last", "Ar"): {
        "color": "#1d4ed8",       # Deep Blue
        "linestyle": "--",
        "marker": "^",
        "label": "S2_last: Freeze Last (Ar → {tgt})"
    },
    ("S2_first", "Ar"): {
        "color": "#0ea5e9",       # Bright Sky
        "linestyle": "-.",
        "marker": "v",
        "label": "S2_first: Freeze First (Ar → {tgt})"
    },
    ("S2_mid", "Ar"): {
        "color": "#06b6d4",       # Cyan
        "linestyle": ":",
        "marker": "<",
        "label": "S2_mid: Freeze Mid (Ar → {tgt})"
    },
    ("S3", "Ar"): {
        "color": "#0d9488",       # Dark Teal
        "linestyle": ":",
        "marker": "D",
        "label": "S3: Gradual Unfreeze All (Ar → {tgt})"
    },
    ("S3_last", "Ar"): {
        "color": "#0f766e",       # Deep Teal
        "linestyle": "-",
        "marker": "D",
        "label": "S3_last: GU Last (Ar → {tgt})"
    },
    ("S3_first", "Ar"): {
        "color": "#14b8a6",       # Teal
        "linestyle": "-.",
        "marker": "P",
        "label": "S3_first: GU First (Ar → {tgt})"
    },
    ("S3_mid", "Ar"): {
        "color": "#2dd4bf",       # Light Teal
        "linestyle": "--",
        "marker": "X",
        "label": "S3_mid: GU Mid (Ar → {tgt})"
    },
    # Transfer from O2
    ("S1", "O2"): {
        "color": "#dc2626",       # Crimson Red
        "linestyle": "-",
        "marker": "s",
        "label": "S1: Full FT (O2 → {tgt})"
    },
    ("S2", "O2"): {
        "color": "#ea580c",       # Vivid Orange
        "linestyle": "--",
        "marker": "v",
        "label": "S2: Frozen All (O2 → {tgt})"
    },
    ("S2_last", "O2"): {
        "color": "#b91c1c",       # Dark Red
        "linestyle": "--",
        "marker": "^",
        "label": "S2_last: Freeze Last (O2 → {tgt})"
    },
    ("S2_first", "O2"): {
        "color": "#f97316",       # Orange
        "linestyle": "-.",
        "marker": "v",
        "label": "S2_first: Freeze First (O2 → {tgt})"
    },
    ("S2_mid", "O2"): {
        "color": "#f59e0b",       # Amber
        "linestyle": ":",
        "marker": "<",
        "label": "S2_mid: Freeze Mid (O2 → {tgt})"
    },
    ("S3", "O2"): {
        "color": "#b45309",       # Warm Amber
        "linestyle": ":",
        "marker": "p",
        "label": "S3: Gradual Unfreeze All (O2 → {tgt})"
    },
    ("S3_last", "O2"): {
        "color": "#9a3412",       # Deep Rust
        "linestyle": "-",
        "marker": "D",
        "label": "S3_last: GU Last (O2 → {tgt})"
    },
    ("S3_first", "O2"): {
        "color": "#c2410c",       # Burnt Orange
        "linestyle": "-.",
        "marker": "P",
        "label": "S3_first: GU First (O2 → {tgt})"
    },
    ("S3_mid", "O2"): {
        "color": "#d97706",       # Golden Amber
        "linestyle": "--",
        "marker": "X",
        "label": "S3_mid: GU Mid (O2 → {tgt})"
    },
    # Transfer from C4F8
    ("S1", "C4F8"): {
        "color": "#7c3aed",       # Purple
        "linestyle": "-",
        "marker": "s",
        "label": "S1: Full FT (C4F8 → {tgt})"
    },
    ("S2", "C4F8"): {
        "color": "#9333ea",
        "linestyle": "--",
        "marker": "^",
        "label": "S2: Frozen All (C4F8 → {tgt})"
    },
    ("S2_last", "C4F8"): {
        "color": "#6d28d9",
        "linestyle": "--",
        "marker": "^",
        "label": "S2_last: Freeze Last (C4F8 → {tgt})"
    },
    ("S2_first", "C4F8"): {
        "color": "#a855f7",
        "linestyle": "-.",
        "marker": "v",
        "label": "S2_first: Freeze First (C4F8 → {tgt})"
    },
    ("S2_mid", "C4F8"): {
        "color": "#c084fc",
        "linestyle": ":",
        "marker": "<",
        "label": "S2_mid: Freeze Mid (C4F8 → {tgt})"
    },
    ("S3", "C4F8"): {
        "color": "#c026d3",
        "linestyle": ":",
        "marker": "D",
        "label": "S3: Gradual Unfreeze All (C4F8 → {tgt})"
    },
    ("S3_last", "C4F8"): {
        "color": "#86198f",
        "linestyle": "-",
        "marker": "D",
        "label": "S3_last: GU Last (C4F8 → {tgt})"
    },
    ("S3_first", "C4F8"): {
        "color": "#a21caf",
        "linestyle": "-.",
        "marker": "P",
        "label": "S3_first: GU First (C4F8 → {tgt})"
    },
    ("S3_mid", "C4F8"): {
        "color": "#e879f9",
        "linestyle": "--",
        "marker": "X",
        "label": "S3_mid: GU Mid (C4F8 → {tgt})"
    }
}


def plot_dataset_overview_F1(out_dir):
    """
    Figure F1 (Section 10): Dataset Overview.
    Scatter Power-Pressure operating windows, output rate distributions, and radial profiles across Ar, O2, and C4F8.
    """
    datasets_cfg = load_dataset_registry(os.path.join(PROJECT_ROOT, "configs", "datasets.yaml"))
    gases = ["Ar", "O2", "C4F8"]
    colors = {"Ar": "#2563eb", "O2": "#dc2626", "C4F8": "#059669"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Operating Conditions Window (Power vs Pressure)
    ax1 = axes[0]
    for g in gases:
        df, _, _ = load_raw_dataset(datasets_cfg[g], root_dir=PROJECT_ROOT)
        ax1.scatter(df["Power"], df["Pressure"] * 1000.0, label=g, alpha=0.5, color=colors[g], s=18)
    ax1.set_xlabel("Power (W)", fontsize=11)
    ax1.set_ylabel("Pressure (mTorr)", fontsize=11)
    ax1.set_title("(a) Power-Pressure Operating Window", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    # Panel 2: Distribution of Average Etch/Deposition Rates
    ax2 = axes[1]
    for g in gases:
        df, _, out_cols = load_raw_dataset(datasets_cfg[g], root_dir=PROJECT_ROOT)
        rates = df[out_cols].mean(axis=1)
        ax2.hist(rates, bins=35, alpha=0.5, label=f"{g} ({datasets_cfg[g]['rate_type']})", color=colors[g])
    ax2.set_xlabel("Average Rate (nm/min)", fontsize=11)
    ax2.set_ylabel("Sample Count", fontsize=11)
    ax2.set_title("(b) Rate Distributions across Chemistries", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9)

    # Panel 3: Representative Radial Profiles across the 10 Wafer Points
    ax3 = axes[2]
    points = np.arange(1, 11)
    for g in gases:
        df, _, out_cols = load_raw_dataset(datasets_cfg[g], root_dir=PROJECT_ROOT)
        mean_profile = df[out_cols].mean(axis=0).values
        std_profile = df[out_cols].std(axis=0).values
        ax3.plot(points, mean_profile, marker="o", label=g, color=colors[g], linewidth=2)
        ax3.fill_between(points, mean_profile - std_profile, mean_profile + std_profile, alpha=0.15, color=colors[g])
    ax3.set_xlabel("Wafer Radial Point Index (1: Center -> 10: Edge)", fontsize=10)
    ax3.set_ylabel("Mean Rate +/- 1 Std (nm/min)", fontsize=11)
    ax3.set_title("(c) Radial Wafer Uniformity Profile", fontsize=11, fontweight="bold")
    ax3.set_xticks(points)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(fontsize=10)

    plt.suptitle("Figure F1: Multi-Gas COBRA Surrogates Dataset Overview", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_F1_datasets_overview.png")
    tmp_path = out_path + ".tmp.png"
    plt.savefig(tmp_path, dpi=300, bbox_inches="tight")
    os.replace(tmp_path, out_path)
    plt.close()
    print(f"Generated Figure F1: {out_path}")


def plot_phase0_parity_and_residuals(out_dir):
    """
    Figure F6 (Section 10): Parity plots (PBM vs NN Predicted) on unseen test set.
    """
    gases = ["Ar", "O2", "C4F8"]
    colors = {"Ar": "#2563eb", "O2": "#dc2626", "C4F8": "#059669"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, gas in enumerate(gases):
        comp_file = os.path.join(PROJECT_ROOT, "results", "runs", gas, "None", "S0", "Nfull", "seed0", "comparison.txt")
        ax = axes[idx]
        if os.path.exists(comp_file):
            df = pd.read_csv(comp_file, sep="\t")
            pred_cols = [c for c in df.columns if c.endswith("_pred")]
            tar_cols = [c.replace("_pred", "") for c in pred_cols]

            y_true = df[tar_cols].values.flatten()
            y_pred = df[pred_cols].values.flatten()

            ax.scatter(y_true, y_pred, alpha=0.4, color=colors[gas], s=12, label="Test Points")
            min_v, max_v = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
            ax.plot([min_v, max_v], [min_v, max_v], "k--", linewidth=1.5, label="Perfect Parity (y=x)")
            ax.set_xlabel("PBM Ground Truth (nm/min)", fontsize=11)
            ax.set_ylabel("Surrogate NN Prediction (nm/min)", fontsize=11)
            ax.set_title(f"{gas} Baseline (Scratch S0, Full)", fontsize=11, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=9)
        else:
            ax.text(0.5, 0.5, f"No comparison.txt found for {gas}", ha="center", va="center")

    plt.suptitle("Figure F6: Parity Plots (PBM Physics-Based vs NN Predictions)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_F6_parity_plots.png")
    tmp_path = out_path + ".tmp.png"
    plt.savefig(tmp_path, dpi=300, bbox_inches="tight")
    os.replace(tmp_path, out_path)
    plt.close()
    print(f"Generated Figure F6: {out_path}")


def plot_gradient_norms_F13(out_dir, ma_window=20):
    """
    Figure F13 (Section 11.3): Layer Gradient Norms vs Epoch dynamics during transfer learning,
    smoothed with a simple centered moving average for visual clarity.
    Explicitly tracks: Source = Ar -> Target = O2 | Strategy = S1 (Full Fine-Tuning) | Budget = Full | Seed = 0.
    """
    grad_file = os.path.join(PROJECT_ROOT, "results", "runs", "O2", "Ar", "S1", "Nfull", "seed0", "grad_norms.csv")
    if not os.path.exists(grad_file):
        candidates = glob.glob(os.path.join(PROJECT_ROOT, "results", "runs", "*", "*", "*", "*", "*", "grad_norms.csv"))
        grad_file = candidates[0] if candidates else None

    if not grad_file or not os.path.exists(grad_file):
        return

    df_grad = pd.read_csv(grad_file, sep="\t")
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    # Meaningful human-readable layer mapping
    LAYER_META = {
        "layers.0.weight": ("Hidden 1 (4→20) Weights", "#2563eb", "-", 2.2),
        "layers.0.bias":   ("Hidden 1 (4→20) Biases", "#60a5fa", "--", 1.7),
        "layers.1.weight": ("Hidden 2 (20→20) Weights", "#059669", "-", 2.2),
        "layers.1.bias":   ("Hidden 2 (20→20) Biases", "#34d399", "--", 1.7),
        "layers.2.weight": ("Hidden 3 (20→20) Weights", "#d97706", "-", 2.2),
        "layers.2.bias":   ("Hidden 3 (20→20) Biases", "#fbbf24", "--", 1.7),
        "out.weight":      ("Output (20→10) Weights", "#dc2626", "-", 2.4),
        "out.bias":        ("Output (20→10) Biases", "#f87171", "--", 1.7)
    }

    layer_cols = [c for c in df_grad.columns if c != "epoch"]
    for col in layer_cols:
        y_smooth = df_grad[col].rolling(window=ma_window, center=True, min_periods=1).mean()
        meta = LAYER_META.get(col)
        if meta:
            lbl, col_code, ls, lw = meta
            ax.plot(df_grad["epoch"], y_smooth, label=lbl, color=col_code, linestyle=ls, linewidth=lw)
        else:
            short_lbl = col.replace(".weight", " (W)").replace(".bias", " (B)")
            ax.plot(df_grad["epoch"], y_smooth, label=short_lbl, linewidth=1.8)

    ax.set_xlabel("Training Epoch", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"$L_2$ Gradient Norm $\|\nabla_\theta \mathcal{L}\|_2$ " + f"({ma_window}-Epoch MA)", fontsize=11, fontweight="bold")
    ax.set_yscale("log")

    # Detailed informative title and metadata
    title_text = (
        f"Figure F13: Layer Gradient Dynamics During Transfer Learning ({ma_window}-Epoch Moving Average)\n"
        r"Experiment: Source = Ar $\rightarrow$ Target = $O_2$ | Strategy = S1 (Full Fine-Tuning) | Budget = Full ($N=1388$) | Seed = 0"
    )
    ax.set_title(title_text, fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5), framealpha=0.95)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_F13_grad_norms.png")
    tmp_path = out_path + ".tmp.png"
    plt.savefig(tmp_path, dpi=300, bbox_inches="tight")
    os.replace(tmp_path, out_path)
    plt.close()
    print(f"Generated Moving Average Figure F13 (window={ma_window}): {out_path}")


def plot_learning_curves_F2(df, out_dir):
    """
    Figure F2 (Section 10): Learning Curves vs Target Data Budget (Absolute Samples), with mean +/- 1 std bands.
    Each condition has a unique color, linestyle, and marker to prevent overlapping confusion.
    """
    targets = df["target"].unique()

    for tgt in targets:
        sub_tgt = df[df["target"] == tgt].copy()
        budget_col = "budget_tag" if "budget_tag" in sub_tgt.columns else "n_target"
        
        # Build unified master budget axis sorted by absolute sample count
        budget_info = sub_tgt[[budget_col, "n_samples"]].drop_duplicates().copy()
        budget_info["n_samples_num"] = budget_info["n_samples"].astype(int)
        budget_info = budget_info.sort_values("n_samples_num").reset_index(drop=True)
        
        if len(budget_info) <= 1:
            continue

        budget_info["x_pos"] = np.arange(len(budget_info))
        budget_map = {row[budget_col]: row["x_pos"] for _, row in budget_info.iterrows()}
        x_labels = [
            f"{row[budget_col]} (N={row['n_samples_num']})" if str(row[budget_col]).lower() == "full" 
            else f"N={row['n_samples_num']}" 
            for _, row in budget_info.iterrows()
        ]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))

        # Order pairs: S0 first, then S1, S2, S3 grouped by source
        pairs = sub_tgt[["strategy", "source"]].drop_duplicates().values
        # Sort so S0 is first, then Ar sources, then O2 sources
        def sort_pair_key(p):
            st, src = p[0], p[1]
            return (0 if st == "S0" else (1 if src == "Ar" else 2), st)
        pairs = sorted(pairs, key=sort_pair_key)

        for strat, src in pairs:
            cond = (sub_tgt["strategy"] == strat) & (sub_tgt["source"] == src)
            s_df = sub_tgt[cond]
            agg = s_df.groupby(budget_col)[["mean_r2", "mape"]].agg(["mean", "std"]).reset_index()

            agg["x_pos"] = agg[budget_col].map(budget_map)
            agg = agg.sort_values("x_pos")

            x_pos = agg["x_pos"].values
            r2_mean = agg[("mean_r2", "mean")]
            r2_std = agg[("mean_r2", "std")].fillna(0)
            mape_mean = agg[("mape", "mean")]
            mape_std = agg[("mape", "std")].fillna(0)

            # Retrieve distinct style
            style_key = (strat, src)
            st_cfg = CURVE_STYLES.get(style_key, {
                "color": "#000000",
                "linestyle": "-",
                "marker": "o",
                "label": f"{strat} ({src} → {tgt})"
            })

            col = st_cfg["color"]
            ls = st_cfg["linestyle"]
            mk = st_cfg["marker"]
            lbl = st_cfg["label"].format(tgt=tgt)

            # Plot R2 and MAPE
            ax1.plot(x_pos, r2_mean, marker=mk, markersize=6, linestyle=ls, label=lbl, color=col, linewidth=2.0)
            ax1.fill_between(x_pos, r2_mean - r2_std, r2_mean + r2_std, alpha=0.10, color=col)

            ax2.plot(x_pos, mape_mean, marker=mk, markersize=6, linestyle=ls, label=lbl, color=col, linewidth=2.0)
            ax2.fill_between(x_pos, mape_mean - mape_std, mape_mean + mape_std, alpha=0.10, color=col)

        for ax, title, ylabel in [
            (ax1, f"Test Mean $R^2$ vs Budget ({tgt})", "Mean $R^2$ (Held-Out Test Set)"),
            (ax2, f"MAPE (%) vs Budget ({tgt})", "MAPE (%) (Held-Out Test Set)")
        ]:
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Target Data Budget: Absolute Sample Count (Train + Val)", fontsize=10.5)
            ax.set_ylabel(ylabel, fontsize=10.5)
            ax.set_xticks(np.arange(len(budget_info)))
            ax.set_xticklabels(x_labels, rotation=15, fontsize=9.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=8.0, loc="lower right" if "R^2" in ylabel else "upper right", framealpha=0.92)

        plt.suptitle(f"Figure F2: Learning Curves on Unseen Test Set - Target: {tgt}", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        out_png = os.path.join(out_dir, f"fig_F2_learning_curves_{tgt}.png")
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Generated distinct Figure F2 for {tgt}: {out_png}")


def main():
    fig_dir = os.path.join(PROJECT_ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Figure F1: Datasets Overview
    plot_dataset_overview_F1(fig_dir)

    # 2. Figure F6: Parity Plots (Ground Truth vs Prediction)
    plot_phase0_parity_and_residuals(fig_dir)

    # 3. Figure F13: Gradient Norm Dynamics (with explicit run info & clear legend)
    plot_gradient_norms_F13(fig_dir)

    # 4. Figure F2: Learning Curves (Phase 1 Baseline & Phase 2 Transfer with distinct colors/styles)
    all_runs_file = os.path.join(PROJECT_ROOT, "results", "all_runs.csv")
    if os.path.exists(all_runs_file):
        df_all = pd.read_csv(all_runs_file, sep="\t", keep_default_na=False)
        df_all["source"] = df_all["source"].replace("", "None")
        plot_learning_curves_F2(df_all, fig_dir)


if __name__ == "__main__":
    main()
