"""Check the CUDA toolchain and both project kernels."""
import sys
from pathlib import Path

import torch
import triton

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from int4_inference.matmul import matmul
from int4_inference.quant import dequantize, quantize, quantize_reference


def main():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise SystemExit("An NVIDIA CUDA device is required.")
    capability = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if capability[0] >= 8 else torch.float16
    print(f"torch {torch.__version__} | triton {triton.__version__} | cuda {torch.version.cuda}")
    print(f"{torch.cuda.get_device_name()} | SM {capability} | activation dtype {dtype}")
    w = torch.tensor([[-7, -2, 0, 7], [0, 0, 0, 0]], dtype=torch.float16, device="cuda")
    packed, scale = quantize(w)
    ref_packed, ref_scale = quantize_reference(w)
    torch.testing.assert_close(packed, ref_packed)
    torch.testing.assert_close(scale, ref_scale)
    x = torch.tensor([[1, 2, 3, 4]], dtype=dtype, device="cuda")
    torch.testing.assert_close(matmul(x, packed, scale), (x.float() @ dequantize(packed, scale).T).to(dtype))
    print("Quantization and W4A16 smoke checks passed.")


if __name__ == "__main__":
    main()
