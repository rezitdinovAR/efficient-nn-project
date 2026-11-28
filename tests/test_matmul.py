import unittest

import torch

from int4_inference.matmul import matmul
from int4_inference.quant import dequantize, quantize


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class MatmulTest(unittest.TestCase):
    def test_odd_dimensions_and_single_token(self):
        weight = torch.randn(19, 67, device="cuda", dtype=torch.float16)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        x = torch.randn(1, 67, device="cuda", dtype=dtype)
        packed, scale = quantize(weight)
        expected = (x.float() @ dequantize(packed, scale, 67).T).to(dtype)
        torch.testing.assert_close(matmul(x, packed, scale), expected, rtol=0.01, atol=0.03)
