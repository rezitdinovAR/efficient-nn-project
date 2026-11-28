import unittest

import torch

from int4_inference.evaluate import window_nll


class EvaluationTest(unittest.TestCase):
    def test_uniform_logits_and_shift_count(self):
        nll, count = window_nll(torch.zeros(1, 3, 4), torch.tensor([[0, 1, 2]]))
        self.assertEqual(count, 2)
        self.assertAlmostEqual(nll.item(), 2.7725887, places=6)
