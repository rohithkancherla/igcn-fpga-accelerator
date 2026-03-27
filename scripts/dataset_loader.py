"""
dataset_loader.py
Loads Cora, Citeseer, and Pubmed datasets via torch_geometric.
Returns numpy arrays compatible with the I-GCN evaluation pipeline.
"""

import numpy as np


def load_dataset(name: str) -> dict:
    """
    Load a benchmark GCN dataset.
    Returns dict with: features, adj, labels, test_mask, num_classes.
    """
    try:
        from torch_geometric.datasets import Planetoid
        import torch_geometric.transforms as T
        import torch

        name_map = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
        dataset = Planetoid(root=f"/tmp/{name}", name=name_map[name.lower()],
                            transform=T.NormalizeFeatures())
        data = dataset[0]

        # Build dense adjacency from edge_index
        n = data.num_nodes
        adj = np.zeros((n, n), dtype=np.float32)
        ei = data.edge_index.numpy()
        adj[ei[0], ei[1]] = 1.0

        return {
            "features":    data.x.numpy(),
            "adj":         adj,
            "labels":      data.y.numpy(),
            "test_mask":   data.test_mask.numpy(),
            "num_classes": dataset.num_classes,
        }

    except ImportError:
        # Fallback: tiny synthetic graph for testing without torch_geometric
        print("[WARN] torch_geometric not found — using synthetic data.")
        n, f, c = 100, 32, 7
        return {
            "features":    np.random.randn(n, f).astype(np.float32),
            "adj":         (np.random.rand(n, n) > 0.9).astype(np.float32),
            "labels":      np.random.randint(0, c, n),
            "test_mask":   np.ones(n, dtype=bool),
            "num_classes": c,
        }
