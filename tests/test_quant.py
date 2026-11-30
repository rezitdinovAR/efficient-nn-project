import unittest

import torch

from int4_inference import dequantize, quantize, quantize_reference
from int4_inference.quant import GROUP_SIZES


class QuantizationTest(unittest.TestCase):
    def test_codes_ties_padding_and_zeros(self):
        weight = torch.tensor([[-7, -.5, 1.5, -1.5, 7], [0, 0, 0, 0, 0]], dtype=torch.float16)
        packed, scales = quantize_reference(weight, 32)
        self.assertEqual(packed.tolist(), [[0x81, 0x6A, 0x8F], [0x88, 0x88, 0x88]])
        torch.testing.assert_close(scales, torch.ones(2, 1))
        torch.testing.assert_close(dequantize(packed, scales, 5, 32),
                                   torch.tensor([[-7., 0, 2, -2, 7], [0, 0, 0, 0, 0]]))

    def test_invalid_inputs(self):
        for weight in (torch.zeros(2, 2), torch.ones(2, dtype=torch.float16),
                       torch.tensor([[float("inf")]], dtype=torch.float16)):
            with self.assertRaises((ValueError, TypeError)):
                quantize_reference(weight)
        with self.assertRaises(ValueError):
            quantize_reference(torch.ones(1, 2, dtype=torch.float16), 3)

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
    def test_triton_agrees_with_reference(self):
        generator = torch.Generator().manual_seed(3)
        for dtype in (torch.float16, torch.bfloat16):
            for k in (137, 138):
                w = torch.randn(k, 5, generator=generator).to(dtype).T
                w[0].zero_()
                w[1].mul_(1e-7)
                w[2].zero_()
                w[2, :3] = torch.tensor([7, -.5, 1.5], dtype=dtype)
                for g in GROUP_SIZES:
                    for sd in (torch.float16, torch.float32):
                        expected = quantize_reference(w, g, scale_dtype=sd)
                        actual = quantize(w.T.contiguous().cuda().T, g, scale_dtype=sd)
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)
                        if not k % 2:
                            self.assertEqual(actual[0].nbytes * 4, w.nbytes)
