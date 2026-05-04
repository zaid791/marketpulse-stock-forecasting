from pathlib import Path
import sys
import unittest

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model import LSTMModel


class SmokeTest(unittest.TestCase):
    def test_lstm_forward_shape(self):
        model = LSTMModel(input_dim=4, hidden_dim=8, num_layers=2)
        x = torch.randn(2, 3, 4)

        y = model(x)

        self.assertEqual(tuple(y.shape), (2, 1))


if __name__ == "__main__":
    unittest.main()