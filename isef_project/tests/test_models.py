import unittest
import torch


from src.models.graphormer import DualObjectiveGraphormer

class TestModels(unittest.TestCase):
    def setUp(self):
        self.model = DualObjectiveGraphormer(node_dim=64, hidden_dim=128)
        self.mock_nodes = torch.randn(10, 64)

    def test_contrastive_head(self):
        out = self.model(self.mock_nodes, task="contrastive")
        # Should return a single embedding for the whole graph (mock pooling)
        self.assertEqual(out.shape, (1, 128))

    def test_regression_head(self):
        out = self.model(self.mock_nodes, task="regression")
        # Should return a single Tc prediction
        self.assertEqual(out.shape, (1, 1))

if __name__ == '__main__':
    unittest.main()
