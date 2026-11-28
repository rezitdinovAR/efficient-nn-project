import torch


def matmul(x, packed, scale):
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16) or not x.shape[1]:
        raise ValueError("Expected BF16 or FP16 activations [M, K] with K > 0")
    if packed.ndim != 2 or not packed.shape[0] or packed.dtype != torch.uint8:
        raise ValueError("Expected nonempty UINT8 packed weights")
    n = packed.shape[0]
    if packed.shape[1] != (x.shape[1] + 1) // 2:
        raise ValueError("Packed weight width does not match activations")
    if scale.shape != (n,) or scale.dtype != torch.float32:
        raise ValueError("Expected one FP32 scale per output feature")
    if not x.is_cuda or torch.version.cuda is None or x.device != packed.device or x.device != scale.device:
        raise ValueError("Inputs must share one CUDA device")
    if not x.shape[0]:
        return x.new_empty((0, n))
    from .kernels import matmul_w4

    return matmul_w4(x, packed, scale.contiguous())
