"""
Analysis and Visualization for Future Lens Non-Compositionality Experiment
==========================================================================
Performs statistical analysis and generates publication-quality plots.
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Style configuration
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})
sns.set_style("whitegrid")

NUM_LAYERS = 28  # GPT-J-6B has 28 transformer layers (+ embedding = 29 total)


def load_results():
    """Load all result CSV files."""
    results = {}

    custom_path = RESULTS_DIR / "logit_lens_custom_eval.csv"
    if custom_path.exists():
        results["custom"] = pd.read_csv(custom_path)
        print(f"Custom eval: {len(results['custom'])} phrases")

    idiomem_path = RESULTS_DIR / "logit_lens_idiomem.csv"
    if idiomem_path.exists():
        results["idiomem"] = pd.read_csv(idiomem_path)
        print(f"IDIOMEM: {len(results['idiomem'])} idioms")

    probe_custom_path = RESULTS_DIR / "probe_custom_eval.csv"
    if probe_custom_path.exists():
        results["probe_custom"] = pd.read_csv(probe_custom_path)

    probe_idiomem_path = RESULTS_DIR / "probe_idiomem.csv"
    if probe_idiomem_path.exists():
        results["probe_idiomem"] = pd.read_csv(probe_idiomem_path)

    return results


def analyze_custom_eval(df):
    """Analyze the custom evaluation dataset with 5 categories."""
    print("\n" + "=" * 70)
    print("ANALYSIS: Custom Evaluation Set")
    print("=" * 70)

    # Category-level summary
    summary = df.groupby("category").agg({
        "full_model_target_prob": ["mean", "std"],
        "full_model_precision_at_1": "mean",
        "max_p1_any_layer": "mean",
        "avg_p1_mid_layers": ["mean", "std"],
        "peak_prob_layer": ["mean", "std"],
        "peak_prob_value": ["mean", "std"],
        "avg_target_prob": ["mean", "std"],
    }).round(4)

    print("\nCategory Summary:")
    print(summary.to_string())

    # Compositionality group comparison
    comp_groups = df.groupby("compositionality").agg({
        "full_model_target_prob": ["mean", "std"],
        "max_p1_any_layer": ["mean", "std"],
        "avg_p1_mid_layers": ["mean", "std"],
        "peak_prob_layer": ["mean", "std"],
        "avg_target_prob": ["mean", "std"],
    }).round(4)

    print("\nCompositionality Group Summary:")
    print(comp_groups.to_string())

    return summary, comp_groups


def statistical_tests(df):
    """Perform statistical tests comparing non-compositional vs compositional phrases."""
    print("\n" + "=" * 70)
    print("STATISTICAL TESTS")
    print("=" * 70)

    results = {}

    # Split by compositionality
    noncomp = df[df["compositionality"] == "non-compositional"]
    comp = df[df["compositionality"] == "compositional"]

    metrics = {
        "full_model_target_prob": "Full Model P(target)",
        "max_p1_any_layer": "Max P@1 Any Layer",
        "avg_p1_mid_layers": "Avg P@1 Middle Layers (10-20)",
        "peak_prob_layer": "Peak Probability Layer",
        "avg_target_prob": "Avg Target Probability",
    }

    for metric_col, metric_name in metrics.items():
        if metric_col not in df.columns:
            continue

        nc_vals = noncomp[metric_col].dropna().values
        c_vals = comp[metric_col].dropna().values

        if len(nc_vals) < 2 or len(c_vals) < 2:
            continue

        # Mann-Whitney U test (non-parametric)
        u_stat, p_value = stats.mannwhitneyu(nc_vals, c_vals, alternative="two-sided")

        # Effect size: Cohen's d
        pooled_std = np.sqrt(
            ((len(nc_vals) - 1) * np.var(nc_vals) + (len(c_vals) - 1) * np.var(c_vals))
            / (len(nc_vals) + len(c_vals) - 2)
        )
        cohens_d = (np.mean(nc_vals) - np.mean(c_vals)) / pooled_std if pooled_std > 0 else 0.0

        # Bootstrap 95% CI for difference in means
        np.random.seed(42)
        n_boot = 10000
        diffs = []
        for _ in range(n_boot):
            nc_boot = np.random.choice(nc_vals, size=len(nc_vals), replace=True)
            c_boot = np.random.choice(c_vals, size=len(c_vals), replace=True)
            diffs.append(np.mean(nc_boot) - np.mean(c_boot))
        ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

        results[metric_col] = {
            "metric_name": metric_name,
            "noncomp_mean": np.mean(nc_vals),
            "noncomp_std": np.std(nc_vals),
            "comp_mean": np.mean(c_vals),
            "comp_std": np.std(c_vals),
            "u_statistic": u_stat,
            "p_value": p_value,
            "cohens_d": cohens_d,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "significant": p_value < 0.05,
        }

        print(f"\n{metric_name}:")
        print(f"  Non-compositional: {np.mean(nc_vals):.4f} +/- {np.std(nc_vals):.4f} (n={len(nc_vals)})")
        print(f"  Compositional:     {np.mean(c_vals):.4f} +/- {np.std(c_vals):.4f} (n={len(c_vals)})")
        print(f"  Mann-Whitney U: {u_stat:.1f}, p = {p_value:.6f}")
        print(f"  Cohen's d: {cohens_d:.3f}")
        print(f"  95% CI for diff: [{ci_low:.4f}, {ci_high:.4f}]")
        sig = "YES" if p_value < 0.05 else "NO"
        print(f"  Significant (p<0.05): {sig}")

    # Kruskal-Wallis test across all 5 categories
    categories = df["category"].unique()
    if len(categories) > 2:
        for metric_col, metric_name in metrics.items():
            groups = [df[df["category"] == cat][metric_col].dropna().values for cat in categories]
            groups = [g for g in groups if len(g) > 0]
            if len(groups) > 2:
                h_stat, p_value = stats.kruskal(*groups)
                print(f"\nKruskal-Wallis for {metric_name} across categories:")
                print(f"  H = {h_stat:.3f}, p = {p_value:.6f}")
                results[f"kruskal_{metric_col}"] = {
                    "h_statistic": h_stat,
                    "p_value": p_value,
                }

    return results


def plot_layer_precision_by_category(df, filename="layer_precision_by_category.png"):
    """Plot precision@1 at each layer, grouped by category."""
    fig, ax = plt.subplots(figsize=(14, 7))

    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    existing_cols = [c for c in p1_cols if c in df.columns]

    if not existing_cols:
        print("No layer P@1 columns found")
        return

    layer_indices = [int(c.split("_")[1]) for c in existing_cols]

    categories = sorted(df["category"].unique())
    colors = sns.color_palette("husl", len(categories))
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    for i, cat in enumerate(categories):
        cat_df = df[df["category"] == cat]
        means = [cat_df[c].mean() for c in existing_cols]
        stds = [cat_df[c].std() for c in existing_cols]
        ax.plot(layer_indices, means, marker=markers[i % len(markers)],
                color=colors[i], label=cat, linewidth=2, markersize=5)
        ax.fill_between(layer_indices,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.15, color=colors[i])

    ax.set_xlabel("Layer")
    ax.set_ylabel("Precision@1")
    ax.set_title("Logit Lens: Precision@1 by Layer and Category\n(predicting first continuation token from prefix hidden state)")
    ax.legend(loc="upper left")
    ax.set_xlim(0, NUM_LAYERS)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_layer_prob_by_category(df, filename="layer_target_prob_by_category.png"):
    """Plot target token probability at each layer, grouped by category."""
    fig, ax = plt.subplots(figsize=(14, 7))

    prob_cols = [f"layer_{l}_target_prob" for l in range(NUM_LAYERS + 1)]
    existing_cols = [c for c in prob_cols if c in df.columns]

    if not existing_cols:
        print("No layer probability columns found")
        return

    layer_indices = [int(c.split("_")[1]) for c in existing_cols]

    categories = sorted(df["category"].unique())
    colors = sns.color_palette("husl", len(categories))

    for i, cat in enumerate(categories):
        cat_df = df[df["category"] == cat]
        means = [cat_df[c].mean() for c in existing_cols]
        ax.plot(layer_indices, means, linewidth=2, color=colors[i], label=cat)

    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Target Token Probability")
    ax.set_title("Logit Lens: Target Token Probability by Layer and Category")
    ax.legend(loc="upper left")
    ax.set_xlim(0, NUM_LAYERS)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_compositionality_comparison(df, filename="compositionality_comparison.png"):
    """Bar plot comparing non-compositional vs compositional phrases."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metrics = [
        ("full_model_target_prob", "Full Model P(target)"),
        ("avg_p1_mid_layers", "Avg P@1 Mid Layers"),
        ("peak_prob_value", "Peak Target Prob"),
    ]

    for ax, (metric, label) in zip(axes, metrics):
        if metric not in df.columns:
            continue
        data = []
        labels = []
        for comp_type in ["non-compositional", "compositional"]:
            vals = df[df["compositionality"] == comp_type][metric].dropna()
            data.append(vals)
            labels.append(comp_type.replace("-", "\n"))

        bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.6)
        colors = ["#4ECDC4", "#FF6B6B"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(label)
        ax.set_ylabel("Score")

    plt.suptitle("Non-Compositional vs Compositional Phrases", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def plot_category_boxplot(df, filename="category_boxplot.png"):
    """Boxplot of key metrics by category."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    metrics = [
        ("full_model_target_prob", "Full Model P(target)"),
        ("avg_p1_mid_layers", "Avg P@1 Mid Layers (10-20)"),
        ("peak_prob_layer", "Peak Probability Layer"),
    ]

    for ax, (metric, label) in zip(axes, metrics):
        if metric not in df.columns:
            continue
        order = sorted(df["category"].unique())
        sns.boxplot(data=df, x="category", y=metric, ax=ax, order=order, palette="Set2")
        ax.set_title(label)
        ax.set_xlabel("Category")
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def plot_layer_compositionality_contrast(df, filename="layer_compositionality_contrast.png"):
    """Plot layer-wise P@1 for compositional vs non-compositional, with difference."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    existing_cols = [c for c in p1_cols if c in df.columns]
    layer_indices = [int(c.split("_")[1]) for c in existing_cols]

    noncomp = df[df["compositionality"] == "non-compositional"]
    comp = df[df["compositionality"] == "compositional"]

    nc_means = [noncomp[c].mean() for c in existing_cols]
    c_means = [comp[c].mean() for c in existing_cols]
    nc_stds = [noncomp[c].std() for c in existing_cols]
    c_stds = [comp[c].std() for c in existing_cols]

    ax1.plot(layer_indices, nc_means, "o-", color="#4ECDC4", label="Non-compositional",
             linewidth=2, markersize=4)
    ax1.fill_between(layer_indices,
                     [m - s for m, s in zip(nc_means, nc_stds)],
                     [m + s for m, s in zip(nc_means, nc_stds)],
                     alpha=0.2, color="#4ECDC4")
    ax1.plot(layer_indices, c_means, "s-", color="#FF6B6B", label="Compositional",
             linewidth=2, markersize=4)
    ax1.fill_between(layer_indices,
                     [m - s for m, s in zip(c_means, c_stds)],
                     [m + s for m, s in zip(c_means, c_stds)],
                     alpha=0.2, color="#FF6B6B")

    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Precision@1")
    ax1.set_title("Logit Lens: Non-Compositional vs Compositional Predictability")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(2))

    # Difference plot
    diffs = [nc - c for nc, c in zip(nc_means, c_means)]
    ax2.bar(layer_indices, diffs, color=["#4ECDC4" if d > 0 else "#FF6B6B" for d in diffs],
            alpha=0.7, width=0.8)
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("P@1 Difference")
    ax2.set_title("Compositionality Gap (Non-comp - Comp)")
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_peak_layer_distribution(df, filename="peak_layer_distribution.png"):
    """Histogram of peak probability layers by compositionality."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for comp_type, color in [("non-compositional", "#4ECDC4"), ("compositional", "#FF6B6B")]:
        vals = df[df["compositionality"] == comp_type]["peak_prob_layer"].dropna()
        ax.hist(vals, bins=range(0, NUM_LAYERS + 2), alpha=0.6, color=color,
                label=comp_type, edgecolor="white", linewidth=0.5, density=True)

    ax.set_xlabel("Peak Probability Layer")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Peak Prediction Layer by Compositionality")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_idiomem_analysis(df, filename="idiomem_analysis.png"):
    """Analysis plots specific to IDIOMEM dataset."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Distribution of full model target probability
    ax = axes[0, 0]
    ax.hist(df["full_model_target_prob"], bins=50, edgecolor="white", color="#4ECDC4", alpha=0.7)
    ax.set_xlabel("Full Model P(target)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Model Confidence\n(Next-Token Probability for Idiom Completions)")
    ax.axvline(x=df["full_model_target_prob"].median(), color="red", linestyle="--",
               label=f"Median: {df['full_model_target_prob'].median():.3f}")
    ax.legend()

    # 2. Avg P@1 at middle layers
    ax = axes[0, 1]
    ax.hist(df["avg_p1_mid_layers"], bins=20, edgecolor="white", color="#FF6B6B", alpha=0.7)
    ax.set_xlabel("Avg P@1 (Middle Layers 10-20)")
    ax.set_ylabel("Count")
    ax.set_title("Future Lens Predictability\n(Avg Precision@1 at Middle Layers)")
    ax.axvline(x=df["avg_p1_mid_layers"].mean(), color="blue", linestyle="--",
               label=f"Mean: {df['avg_p1_mid_layers'].mean():.3f}")
    ax.legend()

    # 3. Peak layer histogram
    ax = axes[1, 0]
    ax.hist(df["peak_prob_layer"], bins=range(0, NUM_LAYERS + 2),
            edgecolor="white", color="#9B59B6", alpha=0.7)
    ax.set_xlabel("Peak Probability Layer")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Peak Prediction Layer\n(Layer where target is most probable)")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))

    # 4. Model confidence vs logit lens predictability
    ax = axes[1, 1]
    ax.scatter(df["full_model_target_prob"], df["avg_target_prob"],
               alpha=0.3, s=20, color="#3498DB")
    ax.set_xlabel("Full Model P(target)")
    ax.set_ylabel("Avg Logit Lens P(target)")
    ax.set_title("Model Confidence vs Logit Lens Predictability")
    # Add correlation
    valid = df[["full_model_target_prob", "avg_target_prob"]].dropna()
    if len(valid) > 2:
        r, p = stats.pearsonr(valid["full_model_target_prob"], valid["avg_target_prob"])
        ax.text(0.05, 0.95, f"r = {r:.3f}, p = {p:.2e}", transform=ax.transAxes,
                verticalalignment="top", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_layer_precision_idiomem(df, filename="idiomem_layer_precision.png"):
    """Plot mean P@1 across layers for IDIOMEM idioms, with memorization split."""
    fig, ax = plt.subplots(figsize=(14, 7))

    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    existing_cols = [c for c in p1_cols if c in df.columns]
    layer_indices = [int(c.split("_")[1]) for c in existing_cols]

    # Split by whether model gets it right
    memorized = df[df["full_model_precision_at_1"] == 1.0]
    not_memorized = df[df["full_model_precision_at_1"] == 0.0]

    mem_means = [memorized[c].mean() for c in existing_cols]
    not_mem_means = [not_memorized[c].mean() for c in existing_cols]
    all_means = [df[c].mean() for c in existing_cols]

    ax.plot(layer_indices, mem_means, "o-", color="#27AE60", label=f"Memorized (n={len(memorized)})",
            linewidth=2, markersize=4)
    ax.plot(layer_indices, not_mem_means, "s-", color="#E74C3C",
            label=f"Not Memorized (n={len(not_memorized)})", linewidth=2, markersize=4)
    ax.plot(layer_indices, all_means, "^--", color="#3498DB", label=f"All (n={len(df)})",
            linewidth=1.5, markersize=4, alpha=0.7)

    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Precision@1")
    ax.set_title("IDIOMEM: Layer-wise Logit Lens Precision\n(Memorized vs Not Memorized Idiom Completions)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def generate_summary_table(df_custom, df_idiomem, stat_results):
    """Generate a summary table for the report."""
    rows = []

    # Custom eval by category
    for cat in sorted(df_custom["category"].unique()):
        cat_df = df_custom[df_custom["category"] == cat]
        rows.append({
            "Dataset": "Custom Eval",
            "Category": cat,
            "N": len(cat_df),
            "Full Model P@1": f"{cat_df['full_model_precision_at_1'].mean():.3f}",
            "Logit Lens Max P@1": f"{cat_df['max_p1_any_layer'].mean():.3f}",
            "Logit Lens Avg P@1 (Mid)": f"{cat_df['avg_p1_mid_layers'].mean():.3f}",
            "Peak Layer": f"{cat_df['peak_prob_layer'].mean():.1f}",
            "Avg Target Prob": f"{cat_df['avg_target_prob'].mean():.4f}",
        })

    # IDIOMEM overall
    rows.append({
        "Dataset": "IDIOMEM",
        "Category": "All Idioms",
        "N": len(df_idiomem),
        "Full Model P@1": f"{df_idiomem['full_model_precision_at_1'].mean():.3f}",
        "Logit Lens Max P@1": f"{df_idiomem['max_p1_any_layer'].mean():.3f}",
        "Logit Lens Avg P@1 (Mid)": f"{df_idiomem['avg_p1_mid_layers'].mean():.3f}",
        "Peak Layer": f"{df_idiomem['peak_prob_layer'].mean():.1f}",
        "Avg Target Prob": f"{df_idiomem['avg_target_prob'].mean():.4f}",
    })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(RESULTS_DIR / "summary_table.csv", index=False)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))
    return summary_df


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    results = load_results()

    if "custom" not in results:
        print("ERROR: No custom eval results found. Run the experiment first.")
        return

    df_custom = results["custom"]
    df_idiomem = results.get("idiomem", pd.DataFrame())

    # =========================================================================
    # Analysis 1: Custom Evaluation Set
    # =========================================================================
    summary, comp_groups = analyze_custom_eval(df_custom)

    # =========================================================================
    # Analysis 2: Statistical Tests
    # =========================================================================
    stat_results = statistical_tests(df_custom)

    # Save statistical results
    with open(RESULTS_DIR / "statistical_tests.json", "w") as f:
        json.dump(stat_results, f, indent=2, default=str)

    # =========================================================================
    # Visualizations
    # =========================================================================
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    plot_layer_precision_by_category(df_custom)
    plot_layer_prob_by_category(df_custom)
    plot_compositionality_comparison(df_custom)
    plot_category_boxplot(df_custom)
    plot_layer_compositionality_contrast(df_custom)
    plot_peak_layer_distribution(df_custom)

    if len(df_idiomem) > 0:
        plot_idiomem_analysis(df_idiomem)
        plot_layer_precision_idiomem(df_idiomem)

        # Combined analysis with both datasets
        df_custom_idioms = df_custom[df_custom["category"] == "idiom"].copy()
        print(f"\nComparison: Custom idioms ({len(df_custom_idioms)}) vs IDIOMEM ({len(df_idiomem)})")
        if len(df_custom_idioms) > 0 and len(df_idiomem) > 0:
            print(f"  Custom idioms avg P@1 mid: {df_custom_idioms['avg_p1_mid_layers'].mean():.4f}")
            print(f"  IDIOMEM avg P@1 mid:       {df_idiomem['avg_p1_mid_layers'].mean():.4f}")

    # Summary table
    summary_df = generate_summary_table(df_custom, df_idiomem, stat_results)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print(f"Results saved to {RESULTS_DIR}")
    print(f"Plots saved to {PLOTS_DIR}")
    print("=" * 70)

    return {
        "summary": summary_df,
        "stat_results": stat_results,
        "df_custom": df_custom,
        "df_idiomem": df_idiomem,
    }


if __name__ == "__main__":
    main()
