import unittest

import torch

from int4_inference.grouped import group_matmul


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class GroupedTest(unittest.TestCase):
    def test_tail_and_zero_group(self):
        torch.manual_seed(8)
        m, n, k = 5, 7, 137
        x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
        code = torch.randint(0, 16, (n, k + 1), device='cuda', dtype=torch.uint8)
        packed = code[:, ::2] | (code[:, 1::2] << 4)
        for g in (64, 128):
            scales = torch.rand(n, (k + g - 1) // g, device='cuda', dtype=torch.float32) / 7
            scales[0, 0] = 0
            w = (code[:, :k].float() - 8) * scales[:, torch.arange(k, device='cuda') // g]
            ref = x.float() @ w.T
            for pre_scale in (False, True):
                out = group_matmul(x, packed, scales, g, pre_scale)
                self.assertLess(((out.float() - ref).norm() / ref.norm()).item(), 0.005)
