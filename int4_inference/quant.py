import torch
from torch.nn.functional import pad


def _check_weight(weight):
    if weight.ndim != 2 or not weight.numel():
        raise ValueError("Expected a nonempty weight matrix [N, K]")
    if weight.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Expected FP16 or BF16 weights")


def quantize_reference(weight):
    _check_weight(weight)
    weight = weight.float()
    scale = weight.abs().amax(dim=1) / 7
    scale = torch.where(scale > 0, scale, 1.0)
    codes = (torch.floor(weight / scale[:, None] + 0.5).clamp(-8, 7) + 8).byte()
    if weight.shape[1] % 2:
        codes = pad(codes, (0, 1), value=8)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scale


def quantize(weight):
    """Pack [N, K] CUDA weights into uint8 [N, ceil(K / 2)] with FP32 scales [N]."""
    _check_weight(weight)
    if not weight.is_cuda or torch.version.cuda is None:
        raise ValueError("Triton quantization requires CUDA")
    from .kernels import quant_pack

    return quant_pack(weight.contiguous())


def dequantize(packed, scale, in_features=None):
    """Restore FP32 weights. Pass the original width to discard padding for odd K."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
    return (codes[:, :in_features].float() - 8) * scale[:, None]


def grouped_dequantize(weight, group_size=128, clip=False):
    """Simulate symmetric group INT4 weights, returned in the input dtype."""
    _check_weight(weight)
    if group_size < 1:
        raise ValueError("group_size must be positive")
    n, k = weight.shape
    groups = pad(weight.float(), (0, (-k) % group_size)).reshape(n, -1, group_size)
    maximum = groups.abs().amax(dim=-1, keepdim=True)
    best, best_error = None, None
    for ratio in ((1.0, 0.95, 0.9, 0.85, 0.8) if clip else (1.0,)):
        scale = maximum * (ratio / 7)
        scale = torch.where(scale > 0, scale, 1.0)
        restored = torch.floor(groups / scale + 0.5).clamp(-8, 7) * scale
        error = (restored - groups).square().mean(dim=-1, keepdim=True)
        if best is None:
            best, best_error = restored, error
        else:
            better = error < best_error
            best, best_error = torch.where(better, restored, best), torch.minimum(error, best_error)
    return best.reshape(n, -1)[:, :k].to(weight.dtype)
