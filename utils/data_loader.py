import networkx as nx
import numpy as np
import pandas as pd
import torch


class GraphDataProcessor:
    """Load an edge-list CSV into an undirected graph and normalized node features."""

    def __init__(self, file_path, device):
        self.file_path = file_path
        self.device = device

    def load_and_process(self):
        print(f"Loading graph data from: {self.file_path}")
        df = pd.read_csv(self.file_path, comment="#")
        if df.shape[1] < 2:
            raise ValueError(f"Expected at least two columns in edge list CSV, got {df.shape[1]}.")

        # Handle headerless numeric CSV edge lists cleanly.
        try:
            float(df.columns[0])
            float(df.columns[1])
            df = pd.read_csv(self.file_path, header=None, comment="#")
        except ValueError:
            pass

        raw_edges = df.iloc[:, :2].dropna().values
        unique_nodes = set()
        for u, v in raw_edges:
            if u != v:
                unique_nodes.add(u)
                unique_nodes.add(v)

        node_mapping = {old_id: new_id for new_id, old_id in enumerate(sorted(unique_nodes))}

        G = nx.Graph()
        G.add_nodes_from(range(len(node_mapping)))

        mapped_edges = []
        for u, v in raw_edges:
            if u == v:
                continue
            mu, mv = node_mapping[u], node_mapping[v]
            if not G.has_edge(mu, mv):
                G.add_edge(mu, mv)
                mapped_edges.append((mu, mv))

        print("Computing node features...")
        degrees = dict(G.degree())
        clustering = nx.clustering(G)
        pagerank = nx.pagerank(G)

        features = [
            [
                degrees[i],
                clustering[i],
                pagerank[i],
                np.log1p(degrees[i]),
            ]
            for i in range(len(node_mapping))
        ]
        features = np.asarray(features, dtype=np.float32)
        features = torch.from_numpy(features).to(self.device)

        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True) + 1e-8
        features = (features - mean) / std

        edge_index = torch.tensor(mapped_edges, dtype=torch.long, device=self.device).t().contiguous()
        n_nodes = G.number_of_nodes()
        if edge_index.numel() > 0:
            max_idx = int(edge_index.max().item())
            min_idx = int(edge_index.min().item())
            if max_idx >= n_nodes or min_idx < 0:
                raise ValueError(
                    f"Edge index range [{min_idx}, {max_idx}] is outside [0, {n_nodes})."
                )

        print(f"Graph processed: {n_nodes} nodes, {G.number_of_edges()} undirected edges.")
        return G, features, edge_index
