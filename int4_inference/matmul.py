import torch

from .quant import check_packed


def matmul(x, packed, scales, group_size=None):
    """Y = X @ dequant(packed)^T одним ядром: FP32-накопление, выход в dtype активаций.

    Первый вызов для новой формы перебирает тайлы (медленно, один раз на степень двойки M).
    """
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected FP16 or BF16 activations [M, K]")
    check_packed(packed, scales, x.shape[1], group_size)
    if not x.is_cuda or torch.version.cuda is None or x.device != packed.device:
        raise ValueError("Inputs must share one NVIDIA CUDA device")
    if not x.shape[0]:
        return x.new_empty((0, packed.shape[0]))
    from .kernels import gemm

    with torch.cuda.device(x.device):
        return gemm(x, packed, scales.contiguous(), group_size)
