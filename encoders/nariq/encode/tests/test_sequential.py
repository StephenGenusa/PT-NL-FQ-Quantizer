"""Statistics of the sequential pass follow the masked objective (paper eq. 1)."""
import unittest

import numpy as np
import torch

from nariq.encode import sequential


class TestHeadStatistics(unittest.TestCase):
    def test_lm_head_inputs_are_the_target_positions(self):
        """The loss reads the lm_head only where the next token is model-written: its input statistics use those
        positions, not the tool outputs that fill most of an agent trace."""
        xs = torch.arange(10, dtype=torch.float32)[:, None].repeat(1, 4)
        mask = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0], np.uint8)  # tokens 2, 3 and 7 are model-written
        rows = sequential.head_rows(xs, mask)
        self.assertEqual(rows[:, 0].tolist(), [1.0, 2.0, 6.0])  # the positions that predict them


if __name__ == "__main__":
    unittest.main()
