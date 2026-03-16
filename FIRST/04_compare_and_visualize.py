# =============================================================================
# FILE: 04_compare_and_visualize.py
# PURPOSE: Generate comparison plots between ANN, ANN2SNN, and Direct SNN
#          These are publication-ready figures for our paper.
#
# OUTPUTS (saved to ./results/):
#   1. accuracy_vs_timesteps.png  — SNN accuracy vs T (key tradeoff plot)
#   2. energy_vs_accuracy.png     — Pareto frontier: accuracy vs energy
#   3. model_comparison.png       — Bar chart comparing all models
#   4. synops_breakdown.png       — Layer-wise spike activity
#   5. summary_table.csv          — All numbers in one table
#
# RUN: python3 04_compare_and_visualize.py
# =============================================================================

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from matplotlib.gridspec import GridSpec

os.makedirs("./results", exist_ok=True)

# ─────────────────────────────────────────────
# Style setup 
# ─────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "lines.linewidth": 2.0,
    "lines.markersize": 8,
})

COLORS = {
    "ann": "#2196F3",       # Blue — ANN baseline
    "ann2snn": "#FF9800",   # Orange — ANN2SNN converted
    "snn_direct": "#4CAF50", # Green — Direct SNN
    "energy": "#F44336",    # Red — energy metric
}


# ─────────────────────────────────────────────
# Load Results
# ─────────────────────────────────────────────
def load_results():
    results = {}
    
    try:
        with open("./checkpoints/ann_results.json") as f:
            results["ann"] = json.load(f)
        print("  ✓ ANN results loaded")
    except FileNotFoundError:
        print("  ✗ ANN results not found — using demo values")
        results["ann"] = {
            "best_test_accuracy": 99.2,
            "inference_time_sec": 2.1,
            "total_parameters": 820042,
        }
    
    try:
        with open("./checkpoints/snn_conversion_results.json") as f:
            results["ann2snn"] = json.load(f)  # list of {T, accuracy, synops, ...}
        print("  ✓ ANN2SNN results loaded")
    except FileNotFoundError:
        print("  ✗ ANN2SNN results not found — using demo values")
        results["ann2snn"] = [
            {"T": 4,   "accuracy": 87.3, "avg_synops_per_sample": 1200, "inference_time_sec": 0.8},
            {"T": 8,   "accuracy": 92.1, "avg_synops_per_sample": 2400, "inference_time_sec": 1.6},
            {"T": 16,  "accuracy": 95.8, "avg_synops_per_sample": 4800, "inference_time_sec": 3.2},
            {"T": 32,  "accuracy": 97.9, "avg_synops_per_sample": 9600, "inference_time_sec": 6.4},
            {"T": 64,  "accuracy": 98.8, "avg_synops_per_sample": 19200, "inference_time_sec": 12.8},
            {"T": 100, "accuracy": 99.0, "avg_synops_per_sample": 30000, "inference_time_sec": 20.0},
        ]
    
    try:
        with open("./checkpoints/snn_direct_results.json") as f:
            results["snn_direct"] = json.load(f)
        print("  ✓ SNN Direct results loaded")
    except FileNotFoundError:
        print("  ✗ SNN Direct results not found — using demo values")
        results["snn_direct"] = {
            "best_test_accuracy": 98.5,
            "T": 4,
            "inference_time_sec": 1.2,
            "avg_synops_per_sample": 1800,
            "estimated_energy_fJ_per_sample": 18000,
            "layer_synops": {
                "features.2": 2400,
                "features.6": 4800,
                "classifier.2": 512,
            }
        }
    
    return results


# ─────────────────────────────────────────────
# PLOT 1: Accuracy vs Timesteps (ANN2SNN)
# This is THE key figure for SNN papers
# ─────────────────────────────────────────────
def plot_accuracy_vs_timesteps(ann2snn_results, ann_accuracy):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    T_values = [r["T"] for r in ann2snn_results]
    accuracies = [r["accuracy"] for r in ann2snn_results]
    
    ax.plot(T_values, accuracies, 
            color=COLORS["ann2snn"], marker='o', label="SNN (ANN2SNN)")
    ax.axhline(y=ann_accuracy, color=COLORS["ann"], 
               linestyle='--', linewidth=1.5, label=f"ANN Baseline ({ann_accuracy:.1f}%)")
    
    # Annotate the crossover point
    for i, (t, a) in enumerate(zip(T_values, accuracies)):
        if a >= ann_accuracy * 0.995:
            ax.annotate(f"T={t}\n{a:.1f}%", 
                       xy=(t, a), xytext=(t+5, a-2),
                       arrowprops=dict(arrowstyle="->", color="gray"),
                       fontsize=10, color=COLORS["ann2snn"])
            break
    
    ax.set_xlabel("Number of Timesteps (T)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("SNN Accuracy vs. Timesteps\n(ANN→SNN Conversion on MNIST)")
    ax.legend(loc="lower right")
    ax.set_ylim([0, 102])   # show full range —> T=4 collapses to 9.36%, hidden at ylim=80
    ax.grid(True, alpha=0.3)
    
    # Secondary x-axis showing relative energy cost
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(T_values)
    ax2.set_xticklabels([f"{t}×" for t in T_values], fontsize=9)
    ax2.set_xlabel("Relative Energy Cost →", fontsize=10, color=COLORS["energy"])
    
    plt.tight_layout()
    plt.savefig("./results/accuracy_vs_timesteps.png")
    print("  Saved: ./results/accuracy_vs_timesteps.png")
    plt.close()


# ─────────────────────────────────────────────
# PLOT 2: Energy vs Accuracy (Pareto curve)
# Shows the fundamental SNN efficiency tradeoff
# ─────────────────────────────────────────────
def plot_energy_accuracy_pareto(ann2snn_results, snn_direct, ann_results):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # ANN2SNN points
    synops = [r["avg_synops_per_sample"] for r in ann2snn_results]
    accs = [r["accuracy"] for r in ann2snn_results]
    T_vals = [r["T"] for r in ann2snn_results]
    
    scatter = ax.scatter(synops, accs, 
                        c=T_vals, cmap='YlOrRd', s=100, 
                        zorder=3, label="SNN (ANN2SNN)")
    plt.colorbar(scatter, ax=ax, label="Timesteps T")
    
    # Connect points with Pareto curve
    ax.plot(synops, accs, color=COLORS["ann2snn"], alpha=0.5, linestyle='-')
    
    # Label T values
    for t, s, a in zip(T_vals, synops, accs):
        ax.annotate(f"T={t}", xy=(s, a), xytext=(s+200, a-0.5), fontsize=9)
    
    # Direct SNN point
    if "avg_synops_per_sample" in snn_direct:
        ax.scatter([snn_direct["avg_synops_per_sample"]], 
                   [snn_direct["best_test_accuracy"]],
                   color=COLORS["snn_direct"], s=200, marker='*', 
                   zorder=4, label=f"SNN Direct (T={snn_direct['T']})")
    
    # ANN point — estimated SynOps from MAC operations
    # For a CNN, we estimate ops: ~2 MACs per op, each MAC ≈ much higher than 1 SynOp
    # Standard MNIST CNN has ~4.4M MACs (each always active, unlike sparse spikes)
    ann_macs = 4_400_000  # estimated
    ax.scatter([ann_macs], [ann_results["best_test_accuracy"]],
               color=COLORS["ann"], s=200, marker='D',
               zorder=4, label=f"ANN Baseline (~{ann_macs/1e6:.1f}M MACs)")
    
    ax.set_xlabel("Synaptic Operations per Sample (SynOps) ↓ Lower is Better")
    ax.set_ylabel("Test Accuracy (%) ↑ Higher is Better")
    ax.set_title("Accuracy vs. Energy Tradeoff\n(SNN SynOps vs. ANN MACs on MNIST)")
    ax.set_xscale("log")   # log scale — linear scale crushes all SNN points to left edge
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("./results/energy_vs_accuracy.png")
    print("  Saved: ./results/energy_vs_accuracy.png")
    plt.close()


# ─────────────────────────────────────────────
# PLOT 3: Model Comparison Bar Chart
# ─────────────────────────────────────────────
def plot_model_comparison(ann, ann2snn_results, snn_direct):
    # Best ANN2SNN result
    best_ann2snn = max(ann2snn_results, key=lambda x: x["accuracy"])

    models = ["ANN\n(CNN)",
              f"SNN\nANN2SNN\n(T={best_ann2snn['T']})",
              f"SNN Direct\n(T={snn_direct['T']})"]
    accuracies = [
        ann["best_test_accuracy"],
        best_ann2snn["accuracy"],
        snn_direct["best_test_accuracy"],
    ]
    colors = [COLORS["ann"], COLORS["ann2snn"], COLORS["snn_direct"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Accuracy bar chart
    bars = ax1.bar(models, accuracies, color=colors, width=0.5, edgecolor='black', linewidth=0.8)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Accuracy Comparison")
    ax1.set_ylim([85, 100])
    for bar, acc in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{acc:.2f}%", ha='center', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # Right subplot — SynOps comparison (NOT inference time).
    # Inference time on CPU is meaningless for SNNs — they are only faster on
    # neuromorphic hardware. Showing CPU times would mislead reviewers.
    ann_macs = 4_400_000  # EEGNet MNIST CNN MACs
    synops_vals = [
        ann_macs,
        best_ann2snn.get("avg_synops_per_sample", 0),
        snn_direct.get("avg_synops_per_sample", 0),
    ]
    synops_labels = ["~4.4M MACs\n(dense)",
                     f"{best_ann2snn.get('avg_synops_per_sample',0):.0f}\nSynOps",
                     f"{snn_direct.get('avg_synops_per_sample',0):.0f}\nSynOps"]
    bars2 = ax2.bar(models, synops_vals, color=colors, width=0.5, edgecolor='black', linewidth=0.8)
    ax2.set_ylabel("Operations per Sample")
    ax2.set_title("Computational Cost Comparison\n(SynOps vs MACs — lower is better)")
    ax2.set_yscale("log")   # log scale — ANN MACs dwarf SNN SynOps
    for bar, lab in zip(bars2, synops_labels):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() * 1.15,
                 lab, ha='center', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle("ANN vs SNN Comparison on MNIST", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig("./results/model_comparison.png")
    print("  Saved: ./results/model_comparison.png")
    plt.close()


# ─────────────────────────────────────────────
# PLOT 4: Layer-wise Spike Activity
# Shows which layers are sparse vs dense — key for hardware design
# ─────────────────────────────────────────────
def plot_synops_breakdown(snn_direct):
    layer_synops = snn_direct.get("layer_synops", {
        "Conv1 LIF": 2400,
        "Conv2 LIF": 4800,
        "FC1 LIF": 512,
    })
    
    layers = list(layer_synops.keys())
    values = list(layer_synops.values())
    total = sum(values)
    percentages = [100 * v / total for v in values]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Bar chart
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(layers)))
    bars = ax1.barh(layers, values, color=colors)
    ax1.set_xlabel("Average Spike Count per Sample")
    ax1.set_title("Synaptic Operations by Layer")
    for bar, v in zip(bars, values):
        ax1.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
                f"{v:.0f}", va='center', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Pie chart
    wedges, texts, autotexts = ax2.pie(
        percentages, labels=layers, autopct='%1.1f%%',
        colors=colors, startangle=90
    )
    ax2.set_title("SynOps Distribution Across Layers")
    
    plt.tight_layout()
    plt.savefig("./results/synops_breakdown.png")
    print("  Saved: ./results/synops_breakdown.png")
    plt.close()


# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
def generate_summary_table(ann, ann2snn_results, snn_direct):
    best_ann2snn = max(ann2snn_results, key=lambda x: x["accuracy"])
    
    data = {
        "Model": ["ANN (CNN)", f"SNN ANN2SNN (T={best_ann2snn['T']})", f"SNN Direct (T={snn_direct['T']})"],
        "Test Accuracy (%)": [
            f"{ann['best_test_accuracy']:.2f}",
            f"{best_ann2snn['accuracy']:.2f}",
            f"{snn_direct['best_test_accuracy']:.2f}",
        ],
        "Inference Time (s)": [
            f"{ann.get('inference_time_sec', '-'):.3f}",
            f"{best_ann2snn.get('inference_time_sec', '-'):.3f}",
            f"{snn_direct.get('inference_time_sec', '-'):.3f}",
        ],
        "SynOps/sample": [
            "N/A (MACs)",
            f"{best_ann2snn.get('avg_synops_per_sample', '-'):.1f}",
            f"{snn_direct.get('avg_synops_per_sample', '-'):.1f}",
        ],
        "Est. Energy (fJ/sample)": [
            "~44,000 (MACs@10pJ)",
            f"{best_ann2snn.get('avg_synops_per_sample', 0) * 10:.1f}",
            f"{snn_direct.get('avg_synops_per_sample', 0) * 10:.1f}",
        ],
        "Parameters": [
            f"{ann.get('total_parameters', '-'):,}",
            "Same as ANN",
            f"{snn_direct.get('total_parameters', '-'):,}",
        ],
    }
    
    df = pd.DataFrame(data)
    df.to_csv("./results/summary_table.csv", index=False)
    
    print("\n  Summary Table:")
    print(df.to_string(index=False))
    print("\n  Saved: ./results/summary_table.csv")
    
    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n--- Loading Results ---")
    results = load_results()
    
    ann = results["ann"]
    ann2snn = results["ann2snn"]
    snn_direct = results["snn_direct"]
    
    print("\n--- Generating Publication Figures ---")
    
    print("\n  [1/4] Accuracy vs Timesteps...")
    plot_accuracy_vs_timesteps(ann2snn, ann["best_test_accuracy"])
    
    print("  [2/4] Energy vs Accuracy Pareto...")
    plot_energy_accuracy_pareto(ann2snn, snn_direct, ann)
    
    print("  [3/4] Model Comparison...")
    plot_model_comparison(ann, ann2snn, snn_direct)
    
    print("  [4/4] SynOps Breakdown...")
    plot_synops_breakdown(snn_direct)
    
    print("\n--- Generating Summary Table ---")
    generate_summary_table(ann, ann2snn, snn_direct)
    
    print(f"\n{'='*60}")
    print(f"  ALL FIGURES SAVED TO ./results/")
    print(f"{'='*60}")
    print(f"  accuracy_vs_timesteps.png  — for SNN methods section")
    print(f"  energy_vs_accuracy.png     — for results/discussion section")
    print(f"  model_comparison.png       — for abstract/conclusion")
    print(f"  synops_breakdown.png       — for hardware analysis section")
    print(f"  summary_table.csv          — for pape")
    print(f"\n  NEXT STEP: Run python3 05_eeg_snn_pipeline.py")
    print(f"  (Apply SNN pipeline to EEG Motor Imagery data)")


if __name__ == "__main__":
    main()