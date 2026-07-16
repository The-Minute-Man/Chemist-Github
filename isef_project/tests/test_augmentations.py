import unittest
import torch


from src.utils.augmentations import CrystalGraphAugmentor

class TestAugmentations(unittest.TestCase):
    def test_jitter_coordinates(self):
        augmentor = CrystalGraphAugmentor(jitter_std=0.1)
        mock_pos = torch.zeros((5, 3))
        jittered_pos = augmentor.jitter_coordinates(mock_pos)

        # Check shapes match
        self.assertEqual(mock_pos.shape, jittered_pos.shape)
        # Check that it's not identical to original (unless noise happened to be exactly 0)
        self.assertFalse(torch.allclose(mock_pos, jittered_pos))

if __name__ == '__main__':
    unittest.main()
