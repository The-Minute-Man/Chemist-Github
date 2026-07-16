"""
graphormer.py
Contains the architecture for the Graph Transformer model adapted for crystal graphs,
including heads for both contrastive learning and regression.
"""
import torch
import torch.nn as nn

class MockGraphormerLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        # Mock self-attention/message passing
        return self.activation(self.linear(x))

class DualObjectiveGraphormer(nn.Module):
    def __init__(self, node_dim=128, hidden_dim=256, num_layers=4):
        super().__init__()

        # Node embedding
        self.node_embedding = nn.Linear(node_dim, hidden_dim)

        # Graphormer layers
        self.layers = nn.ModuleList([
            MockGraphormerLayer(hidden_dim) for _ in range(num_layers)
        ])

        # Unsupervised Contrastive Head (Projection head)
        self.contrastive_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 128) # Project to lower dim for contrastive loss
        )

        # Supervised Regression Head (Predicting Tc)
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1) # Single output for Tc
        )

    def forward_features(self, x, batch_idx=None):
        """
        Extracts global graph features.
        """
        h = self.node_embedding(x)
        for layer in self.layers:
            h = layer(h)

        # Global pooling (mock implementation: just take mean over nodes)
        # In practice, use torch_geometric.nn.global_mean_pool using batch_idx
        if batch_idx is not None:
            # We would use PyG's global pooling here
            pass

        graph_embedding = h.mean(dim=0, keepdim=True) # Mock pooling for 1 graph
        return graph_embedding

    def forward_contrastive(self, x, batch_idx=None):
        """
        Forward pass for unsupervised contrastive learning.
        Returns projected embeddings.
        """
        features = self.forward_features(x, batch_idx)
        return self.contrastive_head(features)

    def forward_regression(self, x, batch_idx=None):
        """
        Forward pass for supervised Tc prediction.
        """
        features = self.forward_features(x, batch_idx)
        return self.regression_head(features)

    def forward(self, x, batch_idx=None, task="regression"):
        if task == "contrastive":
            return self.forward_contrastive(x, batch_idx)
        else:
            return self.forward_regression(x, batch_idx)

if __name__ == "__main__":
    # Simple test
    model = DualObjectiveGraphormer()
    mock_nodes = torch.randn(10, 128) # 10 nodes, 128 features each

    tc_pred = model(mock_nodes, task="regression")
    contrastive_emb = model(mock_nodes, task="contrastive")

    print(f"Tc Prediction shape: {tc_pred.shape}")
    print(f"Contrastive Embedding shape: {contrastive_emb.shape}")
