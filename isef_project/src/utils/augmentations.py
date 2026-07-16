"""
augmentations.py
Contains physically meaningful graph augmentations for contrastive learning
on crystal graphs (e.g., coordinate jittering, node/edge dropping).
"""
import torch

class CrystalGraphAugmentor:
    def __init__(self, jitter_std=0.01, drop_ratio=0.1):
        self.jitter_std = jitter_std
        self.drop_ratio = drop_ratio

    def jitter_coordinates(self, positions):
        """
        Adds Gaussian noise to atomic coordinates to simulate thermal vibrations.
        """
        noise = torch.randn_like(positions) * self.jitter_std
        return positions + noise

    def drop_nodes(self, node_features, edge_index):
        """
        Randomly drops a small fraction of nodes (atoms) from the crystal graph.
        Note: Dropping nodes in a crystal significantly changes its chemistry/physics,
        so this should be used cautiously.
        """
        num_nodes = node_features.size(0)
        # Keep nodes
        keep_prob = torch.rand(num_nodes) > self.drop_ratio

        # In a real implementation with PyTorch Geometric, we would use subgraph sampling
        # Here we just mock the return
        return node_features, edge_index

    def __call__(self, graph_data):
        """
        Applies a random augmentation to the graph data.
        """
        # Mock implementation
        if hasattr(graph_data, 'pos'):
            graph_data.pos = self.jitter_coordinates(graph_data.pos)
        return graph_data

if __name__ == "__main__":
    # Simple test
    augmentor = CrystalGraphAugmentor()
    mock_pos = torch.randn(10, 3)
    jittered = augmentor.jitter_coordinates(mock_pos)
    print("Original pos:", mock_pos[0])
    print("Jittered pos:", jittered[0])
