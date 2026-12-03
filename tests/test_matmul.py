import unittest

import torch

from int4_inference import dequantize, matmul, quantize
from int4_inference.quant import GROUP_SIZES


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class MatmulTest(unittest.TestCase):
    def test_shapes_tails_and_both_scaling_paths(self):
        torch.manual_seed(5)
        for dtype in (torch.bfloat16, torch.float16):
            w = torch.randn(19, 137, device="cuda", dtype=dtype)
            w[0].zero_()
            for group in GROUP_SIZES:
                q, s = quantize(w, group)
                restored = dequantize(q, s, 137, group)
                for m in (1, 17, 128, 512, 2048):
                    x = torch.randn(137, m, device="cuda", dtype=dtype).T
                    x[0].zero_()
                    for pre in ((False, True) if group else (False,)):
                        dense = restored.to(dtype).float() if pre else restored
                        expected = x.float() @ dense.T
                        y = matmul(x, q, s, group, pre_scale=pre)
                        self.assertEqual(y.shape, (m, 19))
                        self.assertEqual(y.dtype, dtype)
                        self.assertEqual(y.device, x.device)
                        self.assertLess((y.float() - expected).norm() /
                                        expected.norm().clamp_min(1e-20), .003)
                        torch.testing.assert_close(y, expected.to(dtype), rtol=.01, atol=.015)

    def test_invalid_contract(self):
        x = torch.zeros(2, 17, device="cuda", dtype=torch.bfloat16)
        q, s = quantize(x, 64)
        with self.assertRaises(ValueError):
            matmul(x, q[:, :-1], s, 64)
        with self.assertRaises(ValueError):
            matmul(x, q, s.cpu(), 64)

    def test_prescale_masks_packed_tail(self):
        w = torch.full((1, 3), 65504, dtype=torch.float16, device="cuda")
        x = w.new_tensor([[1, 0, 0]])
        packed, scales = quantize(w, 32)
        for kernel in ("v1", "v2"):
            with self.subTest(kernel=kernel):
                y = matmul(x, packed, scales, 32, pre_scale=True, kernel=kernel)
                torch.testing.assert_close(y, w[:, :1], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_launch_uses_tensor_device(self):
        with torch.cuda.device(0):
            w = torch.ones((1, 32), dtype=torch.float16, device="cuda:1")
            packed, scales = quantize(w, 32)
            for kernel in ("v1", "v2"):
                with self.subTest(kernel=kernel):
                    y = matmul(w, packed, scales, 32, kernel=kernel)
                    torch.testing.assert_close(y, w.new_full((1, 1), 32))
            self.assertEqual(torch.cuda.current_device(), 0)


    def test_single_token_gemv(self):
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(1, 2048, device="cuda", dtype=dtype)
            w = torch.randn(19, 2048, device="cuda", dtype=dtype)
            q, s = quantize(w, 64, scale_dtype=torch.float16)
            expected = (x.float() @ dequantize(q, s, 2048, 64).T).to(dtype)
            torch.testing.assert_close(matmul(x, q, s, 64), expected, rtol=.01, atol=.01)
