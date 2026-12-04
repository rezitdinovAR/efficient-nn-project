import torch

from .quant import check_packed


def matmul(x, packed, scales, group_size=None, *, pre_scale=False, tune=False, kernel="v1"):
    """Y = X @ dequant(packed)^T одним ядром: FP32-накопление, выход в dtype активаций.

    kernel="v1" — исходные ядра (gemm_v1.py), "v2" — с автоподбором тайлов (gemm_v2.py).
    """
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected FP16 or BF16 activations [M, K]")
    check_packed(packed, scales, x.shape[1], group_size)
    if not x.is_cuda or torch.version.cuda is None or x.device != packed.device:
        raise ValueError("Inputs must share one NVIDIA CUDA device")
    if pre_scale and group_size is None:
        raise ValueError("Pre-scale requires group-wise quantization")
    if kernel == "v1":
        from .gemm_v1 import gemm
    elif kernel == "v2":
        from .gemm_v2 import gemm
    else:
        raise ValueError("kernel must be v1 or v2")

    if not x.shape[0]:
        return x.new_empty((0, packed.shape[0]))
    with torch.cuda.device(x.device):
        return gemm(x, packed, scales.contiguous(), group_size, pre_scale, tune=tune)
