"""
threshold_sweep.py
Adaptive pruning threshold sweep for I-GCN accelerator evaluation.
Sweeps threshold values and reports accuracy, pruning ratio, and latency.
"""

import numpy as np
import torch
import torch.nn.functional as F
from dataset_loader import load_dataset
import csv, time, argparse

THRESHOLD_RANGE = np.arange(0.0, 1.0, 0.05)


def compute_pruning_ratio(edge_weights: np.ndarray, threshold: float) -> float:
    """Fraction of edges pruned at a given threshold."""
    pruned = np.sum(edge_weights < threshold)
    return pruned / len(edge_weights)


def simulate_gcn_inference(features, adj, weights_h, weights_o, threshold):
    """
    Software-level simulation of the HLS accelerator pipeline:
      1. Sparse message passing (threshold-pruned edges)
      2. Layer 1: Linear + ReLU
      3. Layer 2: Linear (logits)
    """
    # Prune adjacency
    adj_pruned = adj.clone()
    adj_pruned[adj_pruned < threshold] = 0.0

    # Row-normalize
    deg = adj_pruned.sum(dim=1, keepdim=True).clamp(min=1e-6)
    adj_norm = adj_pruned / deg

    # GCN layers
    h = F.relu(adj_norm @ features @ weights_h)
    logits = adj_norm @ h @ weights_o
    return logits


def evaluate(dataset_name: str, output_csv: str):
    data = load_dataset(dataset_name)
    features = torch.tensor(data["features"], dtype=torch.float32)
    adj      = torch.tensor(data["adj"], dtype=torch.float32)
    labels   = torch.tensor(data["labels"], dtype=torch.long)
    mask     = torch.tensor(data["test_mask"], dtype=torch.bool)

    in_dim, hidden_dim, out_dim = features.shape[1], 256, data["num_classes"]

    # Random init weights (replace with trained weights for real eval)
    torch.manual_seed(42)
    W_h = torch.randn(in_dim, hidden_dim) * 0.01
    W_o = torch.randn(hidden_dim, out_dim) * 0.01

    edge_weights = adj[adj > 0].numpy()

    rows = []
    print(f"\n{'Threshold':>10} {'Pruning%':>10} {'Accuracy%':>12} {'Latency(ms)':>13}")
    print("-" * 50)

    for thresh in THRESHOLD_RANGE:
        t0 = time.perf_counter()
        logits = simulate_gcn_inference(features, adj, W_h, W_o, float(thresh))
        latency_ms = (time.perf_counter() - t0) * 1000

        preds = logits.argmax(dim=1)
        acc = (preds[mask] == labels[mask]).float().mean().item() * 100
        prune_pct = compute_pruning_ratio(edge_weights, float(thresh)) * 100

        row = {
            "threshold": round(float(thresh), 2),
            "pruning_ratio_pct": round(prune_pct, 2),
            "accuracy_pct": round(acc, 2),
            "latency_ms": round(latency_ms, 4),
        }
        rows.append(row)
        print(f"{thresh:>10.2f} {prune_pct:>10.2f} {acc:>12.2f} {latency_ms:>13.4f}")

    # Write CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="I-GCN adaptive threshold sweep")
    parser.add_argument("--dataset", choices=["cora", "citeseer", "pubmed"], default="cora")
    parser.add_argument("--output", default="results/threshold_sweep.csv")
    args = parser.parse_args()
    evaluate(args.dataset, args.output)
