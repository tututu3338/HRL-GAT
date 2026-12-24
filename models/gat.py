import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    """Multi-layer Graph Attention Network encoder with residual connections."""

    def __init__(self, in_dim, hidden_dim, out_dim, device, heads=8):
        super().__init__()
        self.device = device
        self.heads = heads

        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}).")

        self.gat1 = GATConv(in_dim, hidden_dim // heads, heads=heads).to(self.device)
        self.gat2 = GATConv(hidden_dim, hidden_dim // heads, heads=heads).to(self.device)
        self.gat3 = GATConv(hidden_dim, out_dim, heads=1, concat=False).to(self.device)

        self.res1 = nn.Linear(in_dim, hidden_dim).to(self.device)
        self.res2 = nn.Linear(hidden_dim, hidden_dim).to(self.device)
        self.res3 = nn.Linear(hidden_dim, out_dim).to(self.device)

        self.bn1 = nn.BatchNorm1d(hidden_dim).to(self.device)
        self.bn2 = nn.BatchNorm1d(hidden_dim).to(self.device)

        self._init_weights()

    def _init_weights(self):
        for layer in (self.gat1, self.gat2, self.gat3):
            if hasattr(layer, "lin") and layer.lin is not None:
                nn.init.xavier_normal_(layer.lin.weight)
                if layer.lin.bias is not None:
                    nn.init.zeros_(layer.lin.bias)
        for layer in (self.res1, self.res2, self.res3):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, edge_index):
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        h1 = self.bn1(self.gat1(x, edge_index) + self.res1(x))
        h1 = F.relu(F.dropout(h1, p=0.1, training=self.training))

        h2 = self.bn2(self.gat2(h1, edge_index) + self.res2(h1))
        h2 = F.relu(F.dropout(h2, p=0.1, training=self.training))

        return self.gat3(h2, edge_index) + self.res3(h2)

    def pretrain(self, features, edge_index, epochs=500, lambda_smooth=0.1, lr=1e-3, max_edges=10000):
        """Self-supervised contrastive and WIC-weighted Laplacian smoothing pretraining.

        Objective:
            L_pre = L_con + lambda_smooth * L_smooth
        """
        features = features.to(self.device)
        edge_index = edge_index.to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()

        num_total_edges = edge_index.size(1)
        if num_total_edges == 0:
            raise ValueError("Graph contains no edges for GAT pretraining.")

        src, dst = edge_index[0], edge_index[1]
        node_degrees = torch.zeros(features.size(0), device=self.device)
        ones = torch.ones(num_total_edges, dtype=torch.float32, device=self.device)
        node_degrees.scatter_add_(0, src, ones)
        node_degrees.scatter_add_(0, dst, ones)
        node_degrees = node_degrees.clamp(min=1.0)

        for epoch in range(epochs):
            optimizer.zero_grad()
            encoded = self(features, edge_index)

            num_edges = min(max_edges, num_total_edges)
            edge_idx = torch.randperm(num_total_edges, device=self.device)[:num_edges]
            pos_edges = edge_index[:, edge_idx]
            neg_edges = torch.randint(0, features.size(0), (2, num_edges), device=self.device)

            pos_score = torch.sum(encoded[pos_edges[0]] * encoded[pos_edges[1]], dim=1)
            neg_score = torch.sum(encoded[neg_edges[0]] * encoded[neg_edges[1]], dim=1)

            labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
            scores = torch.cat([pos_score, neg_score])
            loss_con = F.binary_cross_entropy_with_logits(scores, labels)

            z_diff = encoded[pos_edges[0]] - encoded[pos_edges[1]]
            sq_diff = (z_diff ** 2).sum(dim=1)
            edge_weights = 1.0 / node_degrees[pos_edges[1]]
            loss_smooth = (edge_weights * sq_diff).mean()

            loss = loss_con + lambda_smooth * loss_smooth
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            optimizer.step()

            if (epoch + 1) % max(1, epochs // 10) == 0 or (epoch + 1) == epochs:
                print(
                    f"Pretrain Epoch {epoch + 1}/{epochs} | "
                    f"L_con: {loss_con.item():.4f} | "
                    f"L_smooth: {loss_smooth.item():.4f} | "
                    f"Total: {loss.item():.4f}"
                )

        self.eval()
