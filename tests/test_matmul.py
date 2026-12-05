import sys
import unittest
from unittest.mock import patch

import torch

from int4_inference import dequantize, matmul, quantize
from int4_inference.quant import GROUP_SIZES


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class MatmulTest(unittest.TestCase):
    def check(self, n, k, tokens, dtypes=(torch.bfloat16, torch.float16)):
        torch.manual_seed(5)
        for dtype in dtypes:
            w = torch.randn(n, k, device="cuda", dtype=dtype)
            w[0].zero_()
            for group in GROUP_SIZES:
                q, s = quantize(w, group)
                restored = dequantize(q, s, k, group)
                for m in tokens:
                    # Плотная и транспонированная раскладка активаций.
                    for x in (torch.randn(m, k, device="cuda", dtype=dtype),
                              torch.randn(k, m, device="cuda", dtype=dtype).T):
                        expected = x.float() @ restored.T
                        y = matmul(x, q, s, group)
                        self.assertEqual((y.shape, y.dtype, y.device), ((m, n), dtype, x.device))
                        self.assertLess((y.float() - expected).norm() /
                                        expected.norm().clamp_min(1e-20), .003)

    def test_tails(self):
        self.check(19, 137, (1, 17, 128, 512))

    def test_llama_width_and_gemv(self):
        self.check(130, 2048, (1, 2, 128), dtypes=(torch.bfloat16,))

    def test_invalid_contract(self):
        x = torch.zeros(2, 17, device="cuda", dtype=torch.bfloat16)
        q, s = quantize(x, 64)
        with self.assertRaises(ValueError):
            matmul(x, q[:, :-1], s, 64)
        with self.assertRaises(ValueError):
            matmul(x, q, s.cpu(), 64)
        with self.assertRaises(ValueError):
            matmul(x, q, s.half(), 64)

    def test_layouts_are_tuned_separately(self):
        from int4_inference import kernels

        w = torch.randn(48, 192, device="cuda", dtype=torch.bfloat16)
        q, s = quantize(w, 64)
        x = torch.randn(24, 192, device="cuda", dtype=torch.bfloat16)
        before = len(kernels._tuned.cache)
        matmul(x, q, s, 64)
        matmul(x.T.contiguous().T, q, s, 64)
        self.assertGreaterEqual(len(kernels._tuned.cache), before + 2)
        for fields in kernels._tuned.cache:
            self.assertIn(str(kernels._gpu_id(x.device)), map(str, fields))

    def test_check_command(self):
        import benchmark
        from int4_inference import kernels

        with patch.object(kernels, "gemm", wraps=kernels.gemm) as spy:
            with patch.object(sys, "argv", ["benchmark.py", "check"]):
                benchmark.main()
        self.assertEqual(spy.call_count, 1)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_launch_uses_tensor_device(self):
        with torch.cuda.device(0):
            w = torch.ones((1, 32), dtype=torch.float16, device="cuda:1")
            packed, scales = quantize(w, 32)
            torch.testing.assert_close(matmul(w, packed, scales, 32), w.new_full((1, 1), 32))
            self.assertEqual(torch.cuda.current_device(), 0)
