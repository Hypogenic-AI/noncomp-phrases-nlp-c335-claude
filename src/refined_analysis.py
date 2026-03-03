"""
Refined Analysis: Controlling for confounds and deeper investigation
====================================================================
The initial analysis revealed that phrase length and frequency heavily
confound the simple non-compositional vs compositional comparison.

This script performs more controlled analyses:
1. Compare only phrases where the model is confident (high next-token prob)
2. Analyze the IDIOMEM dataset which has memorization metadata
3. Look at the layer profile shape (early emergence = memorization signal)
4. Compare linear probe vs logit lens results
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

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})
sns.set_style("whitegrid")
NUM_LAYERS = 28


def load_results():
    df_custom = pd.read_csv(RESULTS_DIR / "logit_lens_custom_eval.csv")
    df_idiomem = pd.read_csv(RESULTS_DIR / "logit_lens_idiomem.csv")
    df_probe_custom = pd.read_csv(RESULTS_DIR / "probe_custom_eval.csv") if (RESULTS_DIR / "probe_custom_eval.csv").exists() else None
    df_probe_idiomem = pd.read_csv(RESULTS_DIR / "probe_idiomem.csv") if (RESULTS_DIR / "probe_idiomem.csv").exists() else None

    # Load idiomem metadata
    idiomem_meta = []
    with open(PROJECT_ROOT / "datasets" / "idiomem.jsonl") as f:
        for line in f:
            idiomem_meta.append(json.loads(line))

    return df_custom, df_idiomem, df_probe_custom, df_probe_idiomem, idiomem_meta


def analyze_layer_profiles(df, label):
    """Analyze the shape of layer-wise predictability profiles."""
    print(f"\n{'='*70}")
    print(f"LAYER PROFILE ANALYSIS: {label}")
    print(f"{'='*70}")

    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    prob_cols = [f"layer_{l}_target_prob" for l in range(NUM_LAYERS + 1)]
    existing_p1 = [c for c in p1_cols if c in df.columns]
    existing_prob = [c for c in prob_cols if c in df.columns]

    # For each phrase, compute:
    # 1. First layer where P@1=1 (onset layer)
    # 2. Layer with peak target probability
    # 3. Whether prediction emerges in early (0-9), middle (10-19), or late (20-28) layers

    results = []
    for _, row in df.iterrows():
        p1_values = [row[c] for c in existing_p1]
        prob_values = [row[c] for c in existing_prob]

        # Onset layer: first layer with P@1 = 1
        onset = None
        for i, v in enumerate(p1_values):
            if v == 1.0:
                onset = i
                break

        # Layer region with highest average probability
        early_prob = np.mean(prob_values[1:10]) if len(prob_values) > 10 else 0
        mid_prob = np.mean(prob_values[10:20]) if len(prob_values) > 20 else 0
        late_prob = np.mean(prob_values[20:]) if len(prob_values) > 20 else 0

        results.append({
            "prefix": row["prefix"],
            "continuation": row["continuation"],
            "category": row["category"],
            "full_model_p1": row["full_model_precision_at_1"],
            "full_model_prob": row["full_model_target_prob"],
            "onset_layer": onset,
            "peak_layer": row["peak_prob_layer"],
            "early_avg_prob": early_prob,
            "mid_avg_prob": mid_prob,
            "late_avg_prob": late_prob,
            "max_prob": max(prob_values),
        })

    result_df = pd.DataFrame(results)

    # Focus on memorized phrases (model gets P@1=1)
    memorized = result_df[result_df["full_model_p1"] == 1.0]
    not_memorized = result_df[result_df["full_model_p1"] == 0.0]

    print(f"\nTotal phrases: {len(result_df)}")
    print(f"Memorized (model P@1=1): {len(memorized)}")
    print(f"Not memorized (model P@1=0): {len(not_memorized)}")

    if len(memorized) > 0:
        print(f"\n--- Memorized phrases ---")
        print(f"Mean onset layer: {memorized['onset_layer'].dropna().mean():.1f}")
        print(f"Mean peak layer: {memorized['peak_layer'].mean():.1f}")
        print(f"Avg early prob: {memorized['early_avg_prob'].mean():.4f}")
        print(f"Avg mid prob:   {memorized['mid_avg_prob'].mean():.4f}")
        print(f"Avg late prob:  {memorized['late_avg_prob'].mean():.4f}")

        if "category" in memorized.columns:
            for cat in sorted(memorized["category"].unique()):
                cat_mem = memorized[memorized["category"] == cat]
                print(f"\n  {cat} (n={len(cat_mem)}):")
                onset_vals = cat_mem["onset_layer"].dropna()
                print(f"    Onset: {onset_vals.mean():.1f} +/- {onset_vals.std():.1f}" if len(onset_vals) > 0 else "    No onset")
                print(f"    Peak:  {cat_mem['peak_layer'].mean():.1f} +/- {cat_mem['peak_layer'].std():.1f}")
                print(f"    Early/Mid/Late prob: {cat_mem['early_avg_prob'].mean():.4f} / {cat_mem['mid_avg_prob'].mean():.4f} / {cat_mem['late_avg_prob'].mean():.4f}")

    return result_df


def analyze_idiomem_memorization(df_idiomem, idiomem_meta):
    """Detailed analysis of IDIOMEM dataset with memorization metadata."""
    print(f"\n{'='*70}")
    print("IDIOMEM MEMORIZATION ANALYSIS")
    print(f"{'='*70}")

    # Merge metadata
    meta_df = pd.DataFrame(idiomem_meta)

    # The IDIOMEM data has: hard_to_guess, source, frequent_target_ind, etc.
    # Reconstruct the full phrase from prefix+continuation to match
    df = df_idiomem.copy()

    # Split into memorized vs not
    memorized = df[df["full_model_precision_at_1"] == 1.0]
    not_memorized = df[df["full_model_precision_at_1"] == 0.0]

    print(f"\nTotal idioms analyzed: {len(df)}")
    print(f"Memorized by model (P@1=1): {len(memorized)} ({100*len(memorized)/len(df):.1f}%)")
    print(f"Not memorized (P@1=0): {len(not_memorized)} ({100*len(not_memorized)/len(df):.1f}%)")

    # Compare layer profiles
    prob_cols = [f"layer_{l}_target_prob" for l in range(NUM_LAYERS + 1)]
    existing_prob = [c for c in prob_cols if c in df.columns]
    layers = [int(c.split("_")[1]) for c in existing_prob]

    # Compute layer-wise statistics
    if len(memorized) > 0 and len(not_memorized) > 0:
        mem_probs = [memorized[c].mean() for c in existing_prob]
        not_mem_probs = [not_memorized[c].mean() for c in existing_prob]

        print(f"\nMean target probability by layer region:")
        early_mem = np.mean(mem_probs[1:10])
        mid_mem = np.mean(mem_probs[10:20])
        late_mem = np.mean(mem_probs[20:])
        early_not = np.mean(not_mem_probs[1:10])
        mid_not = np.mean(not_mem_probs[10:20])
        late_not = np.mean(not_mem_probs[20:])

        print(f"  Memorized:     Early={early_mem:.4f}, Mid={mid_mem:.4f}, Late={late_mem:.4f}")
        print(f"  Not Memorized: Early={early_not:.4f}, Mid={mid_not:.4f}, Late={late_not:.4f}")
        print(f"  Ratio (Mem/NotMem): Early={early_mem/max(early_not,1e-8):.1f}x, Mid={mid_mem/max(mid_not,1e-8):.1f}x, Late={late_mem/max(late_not,1e-8):.1f}x")

        # Statistical test: does onset happen earlier for memorized phrases?
        p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
        existing_p1 = [c for c in p1_cols if c in df.columns]

        mem_onsets = []
        for _, row in memorized.iterrows():
            for i, c in enumerate(existing_p1):
                if row[c] == 1.0:
                    mem_onsets.append(i)
                    break

        not_mem_onsets = []
        for _, row in not_memorized.iterrows():
            for i, c in enumerate(existing_p1):
                if row[c] == 1.0:
                    not_mem_onsets.append(i)
                    break

        if mem_onsets and not_mem_onsets:
            print(f"\nOnset layer (first P@1=1):")
            print(f"  Memorized: {np.mean(mem_onsets):.1f} +/- {np.std(mem_onsets):.1f} (n={len(mem_onsets)})")
            print(f"  Not Memorized: {np.mean(not_mem_onsets):.1f} +/- {np.std(not_mem_onsets):.1f} (n={len(not_mem_onsets)})")

            u, p = stats.mannwhitneyu(mem_onsets, not_mem_onsets, alternative="less")
            print(f"  Mann-Whitney U (memorized < not memorized): U={u:.1f}, p={p:.6f}")

    # Key metric: "Future Predictability Score" — can logit lens detect the completion
    # earlier than the final layer?
    print(f"\n--- Future Lens Detection ---")
    print("Can the logit lens detect idiom completions before the final layer?")

    # For memorized idioms, compute how many layers before the end it appears
    p1_cols_exist = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1) if f"layer_{l}_p1" in df.columns]
    for threshold_layer in [10, 14, 18, 22, 25]:
        col = f"layer_{threshold_layer}_p1"
        if col in df.columns:
            count = memorized[col].sum() if len(memorized) > 0 else 0
            pct = 100 * count / len(memorized) if len(memorized) > 0 else 0
            print(f"  At layer {threshold_layer}: {int(count)}/{len(memorized)} memorized idioms detected ({pct:.1f}%)")

    # Analyze by model confidence buckets
    print(f"\n--- Analysis by Model Confidence ---")
    df["confidence_bucket"] = pd.cut(df["full_model_target_prob"],
                                      bins=[0, 0.01, 0.1, 0.5, 1.0],
                                      labels=["<1%", "1-10%", "10-50%", "50-100%"])
    for bucket in ["<1%", "1-10%", "10-50%", "50-100%"]:
        bdf = df[df["confidence_bucket"] == bucket]
        if len(bdf) > 0:
            print(f"  {bucket:8s}: n={len(bdf):4d}, MaxP@1={bdf['max_p1_any_layer'].mean():.3f}, "
                  f"AvgP@1Mid={bdf['avg_p1_mid_layers'].mean():.3f}, "
                  f"AvgProb={bdf['avg_target_prob'].mean():.4f}")

    return memorized, not_memorized


def plot_memorization_layer_profiles(df_idiomem, filename="idiomem_memorization_profiles.png"):
    """Plot layer-wise target probability for memorized vs not memorized, with finer detail."""
    memorized = df_idiomem[df_idiomem["full_model_precision_at_1"] == 1.0]
    not_memorized = df_idiomem[df_idiomem["full_model_precision_at_1"] == 0.0]

    prob_cols = [f"layer_{l}_target_prob" for l in range(NUM_LAYERS + 1)]
    existing_cols = [c for c in prob_cols if c in df_idiomem.columns]
    layers = [int(c.split("_")[1]) for c in existing_cols]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    # Mean +/- SEM
    mem_means = [memorized[c].mean() for c in existing_cols]
    mem_sems = [memorized[c].sem() for c in existing_cols]
    not_means = [not_memorized[c].mean() for c in existing_cols]
    not_sems = [not_memorized[c].sem() for c in existing_cols]

    ax1.plot(layers, mem_means, "o-", color="#27AE60", label=f"Memorized (n={len(memorized)})",
             linewidth=2, markersize=3)
    ax1.fill_between(layers,
                     [m - s for m, s in zip(mem_means, mem_sems)],
                     [m + s for m, s in zip(mem_means, mem_sems)],
                     alpha=0.2, color="#27AE60")
    ax1.plot(layers, not_means, "s-", color="#E74C3C", label=f"Not Memorized (n={len(not_memorized)})",
             linewidth=2, markersize=3)
    ax1.fill_between(layers,
                     [m - s for m, s in zip(not_means, not_sems)],
                     [m + s for m, s in zip(not_means, not_sems)],
                     alpha=0.2, color="#E74C3C")

    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Mean Target Token Probability")
    ax1.set_title("IDIOMEM: Layer-wise Target Probability\n(Memorized vs Not Memorized Idiom Completions)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax1.set_xlim(0, NUM_LAYERS)

    # Ratio plot
    ratios = [m / max(n, 1e-8) for m, n in zip(mem_means, not_means)]
    ax2.bar(layers, ratios, color="#3498DB", alpha=0.7, width=0.8)
    ax2.axhline(y=1.0, color="black", linewidth=0.5, linestyle="--")
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Ratio (Mem/NotMem)")
    ax2.set_title("Memorized / Not-Memorized Probability Ratio")
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, NUM_LAYERS)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_onset_analysis(df_idiomem, filename="idiomem_onset_analysis.png"):
    """Analyze at which layer the correct prediction first appears."""
    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    existing_p1 = [c for c in p1_cols if c in df_idiomem.columns]

    memorized = df_idiomem[df_idiomem["full_model_precision_at_1"] == 1.0]

    # For each memorized idiom, find onset layer
    onsets = []
    for _, row in memorized.iterrows():
        onset = NUM_LAYERS + 1  # default: never detected
        for i, c in enumerate(existing_p1):
            if row[c] == 1.0:
                onset = i
                break
        onsets.append(onset)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram of onset layers
    ax1.hist(onsets, bins=range(0, NUM_LAYERS + 3), edgecolor="white",
             color="#27AE60", alpha=0.7)
    ax1.set_xlabel("Onset Layer (First Layer with P@1=1)")
    ax1.set_ylabel("Count")
    ax1.set_title(f"Onset Layer Distribution for Memorized Idioms (n={len(memorized)})")
    ax1.axvline(x=np.mean(onsets), color="red", linestyle="--",
                label=f"Mean: {np.mean(onsets):.1f}")
    ax1.legend()
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(2))

    # Cumulative detection
    total_mem = len(memorized)
    cumulative = []
    for l in range(NUM_LAYERS + 1):
        detected = sum(1 for o in onsets if o <= l)
        cumulative.append(100 * detected / total_mem)

    ax2.plot(range(NUM_LAYERS + 1), cumulative, "o-", color="#3498DB", linewidth=2, markersize=4)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("% Memorized Idioms Detected")
    ax2.set_title("Cumulative Detection of Memorized Idioms by Layer")
    ax2.set_ylim(0, 105)
    ax2.axhline(y=50, color="gray", linestyle="--", alpha=0.5, label="50%")
    ax2.axhline(y=90, color="gray", linestyle=":", alpha=0.5, label="90%")
    ax2.legend()
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def plot_probe_vs_logit_lens(df_custom, df_probe_custom, filename="probe_vs_logit_lens.png"):
    """Compare linear probe results vs logit lens."""
    if df_probe_custom is None:
        print("No probe results available, skipping probe analysis")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Merge datasets on phrase
    merged = df_custom.merge(df_probe_custom, on=["prefix", "continuation", "category"], suffixes=("_logit", "_probe"))

    if "probe_max_p1" in merged.columns:
        ax = axes[0]
        for cat in sorted(merged["category"].unique()):
            cat_df = merged[merged["category"] == cat]
            ax.scatter(cat_df["max_p1_any_layer"], cat_df["probe_max_p1"],
                       label=cat, alpha=0.7, s=50)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("Logit Lens Max P@1")
        ax.set_ylabel("Linear Probe Max P@1")
        ax.set_title("Logit Lens vs Linear Probe: Max P@1")
        ax.legend()

    # Per-layer comparison for probed layers
    ax = axes[1]
    probe_layers = []
    for col in df_probe_custom.columns:
        if col.startswith("probe_layer_") and col.endswith("_p1"):
            layer = int(col.replace("probe_layer_", "").replace("_p1", ""))
            probe_layers.append(layer)
    probe_layers.sort()

    categories = sorted(merged["category"].unique())
    colors = sns.color_palette("husl", len(categories))

    for i, cat in enumerate(categories):
        cat_df = merged[merged["category"] == cat]
        logit_means = []
        probe_means = []
        for layer in probe_layers:
            logit_col = f"layer_{layer}_p1"
            probe_col = f"probe_layer_{layer}_p1"
            if logit_col in cat_df.columns and probe_col in cat_df.columns:
                logit_means.append(cat_df[logit_col].mean())
                probe_means.append(cat_df[probe_col].mean())
        if logit_means:
            ax.plot(probe_layers[:len(logit_means)], logit_means, "--",
                    color=colors[i], alpha=0.5, linewidth=1)
            ax.plot(probe_layers[:len(probe_means)], probe_means, "o-",
                    color=colors[i], label=cat, linewidth=2, markersize=4)

    ax.set_xlabel("Source Layer")
    ax.set_ylabel("P@1")
    ax.set_title("Linear Probe P@1 by Layer (solid) vs Logit Lens (dashed)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()
    print(f"Saved: {filename}")


def compute_future_lens_lower_bound(df_idiomem):
    """Estimate the lower bound on memorized phrases using Future Lens criteria."""
    print(f"\n{'='*70}")
    print("FUTURE LENS LOWER BOUND ESTIMATION")
    print(f"{'='*70}")

    total = len(df_idiomem)

    # Criterion 1: Model predicts correctly (standard memorization)
    model_memorized = df_idiomem[df_idiomem["full_model_precision_at_1"] == 1.0]
    print(f"\nStandard memorization (model P@1=1): {len(model_memorized)}/{total} ({100*len(model_memorized)/total:.1f}%)")

    # Criterion 2: Logit lens detects at any layer (information is present in hidden states)
    logit_detected = df_idiomem[df_idiomem["max_p1_any_layer"] == 1.0]
    print(f"Logit lens detected (any layer P@1=1): {len(logit_detected)}/{total} ({100*len(logit_detected)/total:.1f}%)")

    # Criterion 3: Logit lens detects at middle layers (strong memorization signal)
    mid_detected = df_idiomem[df_idiomem["avg_p1_mid_layers"] > 0.5]
    print(f"Mid-layer detection (avg P@1 mid > 0.5): {len(mid_detected)}/{total} ({100*len(mid_detected)/total:.1f}%)")

    # Criterion 4: High target probability at any layer
    high_prob = df_idiomem[df_idiomem["peak_prob_value"] > 0.5]
    print(f"High peak probability (> 0.5): {len(high_prob)}/{total} ({100*len(high_prob)/total:.1f}%)")

    # The "Future Lens lower bound": phrases that are detectable from hidden states
    # before the final decoding step
    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    existing_p1 = [c for c in p1_cols if c in df_idiomem.columns]

    # Detectable before layer 25 (not just at the final layer)
    early_detected = []
    for _, row in df_idiomem.iterrows():
        for i, c in enumerate(existing_p1):
            if i <= 24 and row[c] == 1.0:  # Detected at or before layer 24
                early_detected.append(True)
                break
        else:
            early_detected.append(False)

    df_idiomem_copy = df_idiomem.copy()
    df_idiomem_copy["early_detected"] = early_detected
    n_early = sum(early_detected)
    print(f"Early detection (P@1=1 at layer ≤24): {n_early}/{total} ({100*n_early/total:.1f}%)")

    # These are the phrases we can confidently say are memorized as units:
    # The model encodes the completion in its hidden states BEFORE the final output layer
    # This is our "Future Lens lower bound"
    print(f"\n>>> FUTURE LENS LOWER BOUND ON MEMORIZED PHRASES <<<")
    print(f"Of {total} idioms tested:")
    print(f"  - {len(model_memorized)} ({100*len(model_memorized)/total:.1f}%) are correctly predicted by the model")
    print(f"  - {len(logit_detected)} ({100*len(logit_detected)/total:.1f}%) are detectable from hidden states at any layer")
    print(f"  - {n_early} ({100*n_early/total:.1f}%) are detectable from hidden states at middle layers")
    print(f"  - Additional detection beyond model: {len(logit_detected)-len(model_memorized)} phrases")
    print(f"    (logit lens detects completions the model doesn't rank as top-1)")

    return df_idiomem_copy


def plot_comprehensive_summary(df_idiomem, filename="comprehensive_summary.png"):
    """Create a comprehensive summary figure."""
    memorized = df_idiomem[df_idiomem["full_model_precision_at_1"] == 1.0]
    not_memorized = df_idiomem[df_idiomem["full_model_precision_at_1"] == 0.0]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    prob_cols = [f"layer_{l}_target_prob" for l in range(NUM_LAYERS + 1)]
    p1_cols = [f"layer_{l}_p1" for l in range(NUM_LAYERS + 1)]
    existing_prob = [c for c in prob_cols if c in df_idiomem.columns]
    existing_p1 = [c for c in p1_cols if c in df_idiomem.columns]
    layers = list(range(len(existing_prob)))

    # 1. Layer-wise probability (memorized vs not)
    ax = axes[0, 0]
    mem_means = [memorized[c].mean() for c in existing_prob]
    not_means = [not_memorized[c].mean() for c in existing_prob]
    ax.plot(layers, mem_means, "o-", color="#27AE60", label=f"Memorized (n={len(memorized)})", markersize=3)
    ax.plot(layers, not_means, "s-", color="#E74C3C", label=f"Not Mem. (n={len(not_memorized)})", markersize=3)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean P(target)")
    ax.set_title("Target Probability by Layer")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. Layer-wise P@1 (memorized vs not)
    ax = axes[0, 1]
    mem_p1 = [memorized[c].mean() for c in existing_p1]
    not_p1 = [not_memorized[c].mean() for c in existing_p1]
    ax.plot(layers, mem_p1, "o-", color="#27AE60", label="Memorized", markersize=3)
    ax.plot(layers, not_p1, "s-", color="#E74C3C", label="Not Memorized", markersize=3)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean P@1")
    ax.set_title("Precision@1 by Layer")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 3. Onset layer histogram
    ax = axes[0, 2]
    onsets = []
    for _, row in memorized.iterrows():
        onset = NUM_LAYERS + 1
        for i, c in enumerate(existing_p1):
            if row[c] == 1.0:
                onset = i
                break
        onsets.append(onset)
    ax.hist(onsets, bins=range(0, NUM_LAYERS + 3), edgecolor="white", color="#27AE60", alpha=0.7)
    ax.set_xlabel("Onset Layer")
    ax.set_ylabel("Count")
    ax.set_title("When Memorized Idioms First Appear")
    ax.axvline(x=np.mean(onsets), color="red", linestyle="--", label=f"Mean: {np.mean(onsets):.1f}")
    ax.legend(fontsize=9)

    # 4. Model confidence distribution
    ax = axes[1, 0]
    ax.hist(df_idiomem["full_model_target_prob"], bins=50, edgecolor="white", color="#3498DB", alpha=0.7)
    ax.set_xlabel("Full Model P(target)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Model Confidence")
    n_high = (df_idiomem["full_model_target_prob"] > 0.5).sum()
    ax.axvline(x=0.5, color="red", linestyle="--")
    ax.text(0.55, ax.get_ylim()[1] * 0.9, f"P>0.5: {n_high}\n({100*n_high/len(df_idiomem):.0f}%)", fontsize=10)

    # 5. Detection rates by threshold
    ax = axes[1, 1]
    thresholds = list(range(0, NUM_LAYERS + 1))
    detection_rates = []
    for t in thresholds:
        col = f"layer_{t}_p1"
        if col in memorized.columns and len(memorized) > 0:
            detection_rates.append(100 * memorized[col].mean())
        else:
            detection_rates.append(0)
    ax.plot(thresholds, detection_rates, "o-", color="#9B59B6", linewidth=2, markersize=4)
    ax.set_xlabel("Layer")
    ax.set_ylabel("% Memorized Idioms with P@1=1")
    ax.set_title("Detection Rate by Layer")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    # 6. Lower bound summary
    ax = axes[1, 2]
    total = len(df_idiomem)
    model_mem = (df_idiomem["full_model_precision_at_1"] == 1.0).sum()
    logit_any = (df_idiomem["max_p1_any_layer"] == 1.0).sum()
    high_prob = (df_idiomem["peak_prob_value"] > 0.5).sum()
    mid_p1 = (df_idiomem["avg_p1_mid_layers"] > 0.3).sum()

    categories = ["Total\nIdioms", "Model\nP@1=1", "Logit Lens\nDetected", "High Peak\nProb>0.5", "Mid Layer\nP@1>0.3"]
    values = [total, model_mem, logit_any, high_prob, mid_p1]
    colors = ["#BDC3C7", "#27AE60", "#3498DB", "#E67E22", "#9B59B6"]
    bars = ax.bar(categories, values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{val}\n({100*val/total:.0f}%)", ha="center", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("Memorization Detection Summary")
    ax.set_ylim(0, max(values) * 1.2)

    plt.suptitle("Future Lens Analysis of Non-Compositional Phrase Memorization in GPT-J-6B",
                 fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df_custom, df_idiomem, df_probe_custom, df_probe_idiomem, idiomem_meta = load_results()

    # Refined analysis
    profile_custom = analyze_layer_profiles(df_custom, "Custom Eval (60 phrases)")
    profile_idiomem = analyze_layer_profiles(df_idiomem, "IDIOMEM (852 idioms)")

    memorized, not_memorized = analyze_idiomem_memorization(df_idiomem, idiomem_meta)

    df_idiomem_annotated = compute_future_lens_lower_bound(df_idiomem)

    # Visualizations
    plot_memorization_layer_profiles(df_idiomem)
    plot_onset_analysis(df_idiomem)
    plot_probe_vs_logit_lens(df_custom, df_probe_custom)
    plot_comprehensive_summary(df_idiomem)

    # Save all analysis results
    analysis_summary = {
        "custom_eval": {
            "total_phrases": len(df_custom),
            "categories": {cat: int((df_custom["category"] == cat).sum()) for cat in df_custom["category"].unique()},
        },
        "idiomem": {
            "total": len(df_idiomem),
            "memorized": int((df_idiomem["full_model_precision_at_1"] == 1.0).sum()),
            "logit_detected": int((df_idiomem["max_p1_any_layer"] == 1.0).sum()),
            "early_detected": int(df_idiomem_annotated["early_detected"].sum()) if "early_detected" in df_idiomem_annotated.columns else 0,
        },
    }

    with open(RESULTS_DIR / "refined_analysis.json", "w") as f:
        json.dump(analysis_summary, f, indent=2)

    print(f"\nAll refined analysis complete. Results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
