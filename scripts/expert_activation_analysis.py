import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def heatmap(
    csv_path: str,
    out_name: str = "expert_activation_heatmap.svg",
) -> None:
    csv_path = Path(csv_path)
    out_path = Path.cwd() / out_name
    # ---------- Load data ----------
    df = pd.read_csv(csv_path)

    # Auto-detect: first column is layer id, remaining columns are expert activations
    layer_col = df.columns[0]  # First column name
    activations = df.iloc[:, 1:].to_numpy()

    num_layers = activations.shape[0]  # Number of rows
    num_experts = activations.shape[1]  # Number of columns

    # ---------- Plot ----------
    # Dynamically adjust figure size to keep cells roughly square
    base = 0.25  # Base cell size in inches
    fig_w = max(8, num_experts * base)
    fig_h = max(6, num_layers * base)

    plt.figure(figsize=(fig_w, fig_h))
    im = plt.imshow(activations, aspect="auto", cmap="Blues", interpolation="nearest")

    # Color bar
    cbar = plt.colorbar(im)
    cbar.set_label("Activation Count", fontsize=12)

    # Axis labels
    axis_label_fontsize = 20
    plt.xlabel(f"Expert Index (0-{num_experts - 1})", fontsize=axis_label_fontsize)
    plt.ylabel("Model Layer ID", fontsize=axis_label_fontsize)

    # Y-axis ticks: show every layer
    plt.yticks(ticks=np.arange(num_layers), labels=df[layer_col])

    # X-axis ticks: adapt step size to keep the total tick count around <= 16
    step = max(1, num_experts // 16)
    xticks = np.arange(0, num_experts, step)
    plt.xticks(ticks=xticks, labels=xticks)

    # Title
    plt.title(
        "Expert Activation Heatmap\n(dark blue = many activations, light blue = few activations)",
        fontsize=20,
    )

    plt.tight_layout()

    # ---------- Save ----------
    plt.savefig(out_path, format="svg")
    print(f"[OK] Heatmap saved to {out_path.resolve()}")


def build_k_list(num_experts: int, step: int = 4) -> list[int]:
    """Build threshold list: 0, step, 2*step, ..., num_experts."""
    ks = list(range(0, num_experts + 1, step))
    if ks[-1] != num_experts:  # Append the last point if step does not divide evenly
        ks.append(num_experts)
    return ks


def topk_proportions(
    csv_path: str,
    out_name: str = "expert_proportions.csv",
    step: int = 4,
) -> None:
    csv_path = Path(csv_path)
    out_path = Path.cwd() / out_name
    # ---------- Load CSV ----------
    df = pd.read_csv(csv_path)
    layer_col = df.columns[0]  # First column: layer id
    acts = df.iloc[:, 1:].to_numpy()  # shape = (L, N)

    num_layers, num_experts = acts.shape
    ks = build_k_list(num_experts, step)  # 0,4,8,…,N

    # ---------- Total activations and per-row descending sort ----------
    total = acts.sum(axis=1, keepdims=True).astype(float)
    total[total == 0] = 1.0  # Avoid division by zero
    sorted_acts = -np.sort(-acts, axis=1)  # Descending within each row

    # ---------- Compute ratios ----------
    result = {layer_col: df[layer_col]}
    ratios = []  # Collect all layer x K ratios for later 90% lookup
    for k in ks:
        if k == 0:
            ratio = np.zeros(num_layers)
        else:
            topk_sum = sorted_acts[:, :k].sum(axis=1)
            ratio = topk_sum / total.flatten()
        result[f"top{k}"] = ratio
        ratios.append(ratio)

    # ---------- Find the first K with ratio > 90% ----------
    ratio_matrix = np.vstack(ratios).T  # shape = (L, len(ks))
    first_k_over90 = []
    for row in ratio_matrix:
        # Find the first column index with ratio > 0.9
        idx = np.argmax(row > 0.90)
        if row[idx] > 0.90:
            first_k_over90.append(ks[idx])
        else:  # No threshold exceeds 90% for this layer
            first_k_over90.append(np.nan)

    result["first_k_over90"] = first_k_over90

    # ---------- Output ----------
    out_df = pd.DataFrame(result)
    out_df.to_csv(out_path, index=False)
    print(f"[OK] Results saved to {out_path.resolve()}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MoE Expert Activation Analysis")

    parser.add_argument(
        "csv_path",
        type=str,
        help="Path to expert_activations.csv",
    )

    args = parser.parse_args()

    csv_path = args.csv_path

    topk_proportions(csv_path)
    heatmap(csv_path)
