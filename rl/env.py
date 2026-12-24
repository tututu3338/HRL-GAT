import networkx as nx
import numpy as np
import torch
from tqdm import tqdm


class InfluenceEnvironment:
    """WIC influence maximization environment with ECMR candidate screening."""

    def __init__(self, G, node_features, seed=42):
        self.G = G
        self.n_nodes = G.number_of_nodes()
        self.node_features = node_features
        self.rng = np.random.default_rng(seed)

        self.degrees = dict(G.degree())
        self.max_degree = max(self.degrees.values()) if self.degrees else 1

        # Precompute adjacency arrays and WIC activation probabilities p_uv = 1 / d_v.
        self.adj = [list(G.neighbors(u)) for u in range(self.n_nodes)]
        self.inv_degree = np.array(
            [1.0 / max(self.degrees.get(v, 0), 1) for v in range(self.n_nodes)],
            dtype=np.float64,
        )
        self.edge_probs = {}
        for u, v in G.edges():
            self.edge_probs[(u, v)] = self.inv_degree[v]
            self.edge_probs[(v, u)] = self.inv_degree[u]

        print("Computing clustering coefficients...")
        self.clustering_coeffs = nx.clustering(G)

        print("Computing ECMR scores for all nodes...")
        self.ecmr_scores = {
            node: self.calculate_ecmr(node)
            for node in tqdm(range(self.n_nodes), desc="Computing ECMR")
        }
        self.ecmr_sorted_nodes = sorted(
            self.ecmr_scores.items(), key=lambda x: x[1], reverse=True
        )
        self.max_ecmr = max(self.ecmr_scores.values()) if self.ecmr_scores else 1.0
        self.candidate_seeds = self.build_candidate_seed_set()

    def calculate_ecmr(self, node):
        """Compute ECMR score.

        ECMR(v) = (1 + I_1(v) + I_2(v)) * (d_v / d_max + (1 - C_v))
        """
        i_one = 0.0
        i_two = 0.0
        for neighbor in self.adj[node]:
            p_vu = self.inv_degree[neighbor]
            i_one += p_vu
            for second_neighbor in self.adj[neighbor]:
                if second_neighbor != node:
                    i_two += 0.5 * p_vu * self.inv_degree[second_neighbor]

        degree_factor = self.degrees[node] / max(self.max_degree, 1)
        cluster_coef = self.clustering_coeffs.get(node, 0.0)
        return (1.0 + i_one + i_two) * (degree_factor + (1.0 - cluster_coef))

    def build_candidate_seed_set(self):
        k_estimate = max(50, int(self.n_nodes * 0.2))
        candidate_size = min(k_estimate, self.n_nodes)
        candidates = [node for node, _ in self.ecmr_sorted_nodes[:candidate_size]]
        print(f"Built candidate seed set: {len(candidates)} nodes")
        return candidates

    def update_candidate_seeds(self, k, multiplier):
        """Select the top min(multiplier * k, n_nodes) nodes by ECMR score."""
        candidate_size = min(multiplier * k, self.n_nodes)
        self.candidate_seeds = [node for node, _ in self.ecmr_sorted_nodes[:candidate_size]]
        return self.candidate_seeds

    def simulate_influence(self, seed_nodes, mc_iterations=10, rng=None):
        """Monte Carlo influence estimation under the WIC model."""
        if not seed_nodes:
            return 0.0

        valid_seeds = []
        seen = set()
        for n in seed_nodes:
            if isinstance(n, torch.Tensor):
                n = n.detach().cpu().item()
            elif isinstance(n, np.ndarray):
                n = n.item()
            n = int(n)
            if 0 <= n < self.n_nodes and n not in seen:
                valid_seeds.append(n)
                seen.add(n)

        if not valid_seeds:
            return 0.0

        local_rng = rng if rng is not None else self.rng
        adj = self.adj
        inv_degree = self.inv_degree
        total_influence = 0

        for _ in range(mc_iterations):
            activated = set(valid_seeds)
            frontier = list(valid_seeds)
            while frontier:
                new_frontier = []
                for u in frontier:
                    for v in adj[u]:
                        if v not in activated and local_rng.random() < inv_degree[v]:
                            activated.add(v)
                            new_frontier.append(v)
                frontier = new_frontier
            total_influence += len(activated)

        return total_influence / mc_iterations

    def get_reward(self, seed_set, new_seed, mc_iterations=10):
        """Marginal influence gain reward r_t = sigma(S_t U {a_t}) - sigma(S_t)."""
        prev_influence = self.simulate_influence(seed_set, mc_iterations=mc_iterations) if seed_set else 0.0
        new_influence = self.simulate_influence(seed_set + [new_seed], mc_iterations=mc_iterations)
        return new_influence - prev_influence

    def get_heuristic_score(self, node, current_seeds):
        """Structural heuristic score with overlap penalty for hybrid guidance."""
        if node not in self.G:
            return -float("inf")

        degree_score = self.degrees[node] / max(self.max_degree, 1)
        cluster_coef = self.clustering_coeffs.get(node, 0.0)
        overlap_penalty = 0.0
        if current_seeds:
            common_neighbors = sum(1 for seed in current_seeds if self.G.has_edge(node, seed))
            overlap_penalty = common_neighbors / len(current_seeds)

        return 0.6 * degree_score + 0.2 * cluster_coef - 0.2 * overlap_penalty

    def get_structural_features(self, node):
        """Return static structural features [degree_norm, clustering_coef, ecmr_norm]."""
        degree_norm = self.degrees[node] / max(self.max_degree, 1)
        cluster_coef = self.clustering_coeffs.get(node, 0.0)
        ecmr_norm = self.ecmr_scores.get(node, 0.0) / max(self.max_ecmr, 1e-8)
        return [degree_norm, cluster_coef, ecmr_norm]
