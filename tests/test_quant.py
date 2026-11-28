import unittest

import torch

from int4_inference.quant import dequantize, quantize, quantize_reference


class QuantizationTest(unittest.TestCase):
    def test_known_bytes_and_zero_row(self):
        weight = torch.tensor([[-7, -2, 0, 7], [0, 0, 0, 0]], dtype=torch.float16)
        packed, scale = quantize_reference(weight)
        self.assertEqual(packed.tolist(), [[0x61, 0xF8], [0x88, 0x88]])
        torch.testing.assert_close(dequantize(packed, scale), weight.float())

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
    def test_triton_produces_known_bytes_and_quarter_payload(self):
        weight = torch.tensor([[-7, -2, 0, 7], [0, 0, 0, 0]], device="cuda", dtype=torch.float16)
        packed, scale = quantize(weight)
        self.assertEqual(packed.tolist(), [[0x61, 0xF8], [0x88, 0x88]])
        self.assertEqual(packed.nbytes * 4, weight.nbytes)
        torch.testing.assert_close(dequantize(packed, scale), weight.float())
