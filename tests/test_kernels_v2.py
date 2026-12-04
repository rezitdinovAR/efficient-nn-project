import sys
import unittest
from unittest.mock import patch

import torch

from int4_inference import dequantize, matmul, quantize
from int4_inference.quant import GROUP_SIZES


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class KernelsV2Test(unittest.TestCase):
    def check(self, n, k, tokens):
        torch.manual_seed(5)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        w[0].zero_()
        for group in GROUP_SIZES:
            q, s = quantize(w, group)
            restored = dequantize(q, s, k, group)
            for m in tokens:
                for x in (torch.randn(m, k, device="cuda", dtype=torch.bfloat16),
                          torch.randn(k, m, device="cuda", dtype=torch.bfloat16).T):
                    for pre in ((False, True) if group else (False,)):
                        dense = restored.bfloat16().float() if pre else restored
                        expected = x.float() @ dense.T
                        y = matmul(x, q, s, group, pre_scale=pre, kernel="v2")
                        self.assertEqual(y.shape, (m, n))
                        self.assertLess((y.float() - expected).norm() / expected.norm(), .003)

    def test_tails(self):
        self.check(19, 137, (1, 17, 100))

    def test_llama_width_and_gemv(self):
        self.check(130, 2048, (1, 2, 128))

    def test_check_command_runs_selected_kernel(self):
        import benchmark
        from int4_inference import gemm_v1, gemm_v2

        for name, module in (("v1", gemm_v1), ("v2", gemm_v2)):
            with patch.object(module, "gemm", wraps=module.gemm) as spy:
                with patch.object(sys, "argv", ["benchmark.py", "check", "--kernel", name]):
                    benchmark.main()
                self.assertEqual(spy.call_count, 1)

    def test_layouts_are_tuned_separately(self):
        from int4_inference import gemm_v2 as kernels_v2

        w = torch.randn(48, 192, device="cuda", dtype=torch.bfloat16)
        q, s = quantize(w, 64)
        x = torch.randn(24, 192, device="cuda", dtype=torch.bfloat16)
        before = len(kernels_v2._tuned.cache)
        matmul(x, q, s, 64, kernel="v2")
        matmul(x.T.contiguous().T, q, s, 64, kernel="v2")
        self.assertGreaterEqual(len(kernels_v2._tuned.cache), before + 2)
        for fields in kernels_v2._tuned.cache:
            self.assertIn(str(kernels_v2._gpu_id(x.device)), map(str, fields))

    def test_unknown_kernel(self):
        x = torch.zeros(2, 64, device="cuda", dtype=torch.bfloat16)
        q, s = quantize(x, 64)
        with self.assertRaises(ValueError):
            matmul(x, q, s, 64, kernel="v9")
