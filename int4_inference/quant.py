import torch
from torch.nn.functional import pad

GROUP_SIZES = (None, 32, 64, 128, 256)


def group_width(k, group_size):
    if group_size not in GROUP_SIZES:
        raise ValueError("group_size must be None, 32, 64, 128 or 256")
    return k if group_size is None else group_size


def _validate(weight, scale_dtype):
    if weight.ndim != 2 or not weight.numel():
        raise ValueError("Expected a nonempty weight matrix [N, K]")
    if weight.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Expected FP16 or BF16 weights")
    if scale_dtype not in (torch.float32, torch.float16):
        raise TypeError("Expected FP32 or FP16 scales")
    if not torch.isfinite(weight).all().item():
        raise ValueError("Weights must be finite")


def quantize_reference(weight, group_size=None, *, scale_dtype=torch.float32):
    """Independent PyTorch reference using nearest-even rounding."""
    _validate(weight, scale_dtype)
    n, k = weight.shape
    width = group_width(k, group_size)
    groups = pad(weight.float(), (0, (-k) % width)).reshape(n, -1, width)
    maximum = groups.abs().amax(dim=-1)
    minimum = 2**-24 if scale_dtype == torch.float16 else 2**-149
    scales = torch.where(maximum > 0, (maximum / maximum.new_tensor(7)).clamp(min=minimum, max=torch.finfo(scale_dtype).max), 1)
    scales = scales.to(scale_dtype)
    codes = ((groups / scales.float().unsqueeze(-1)).round().clamp(-7, 7) + 8).byte()
    codes = codes.flatten(1)[:, :k]
    codes = pad(codes, (0, k % 2), value=8)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scales


def quantize(weight, group_size=None, *, scale_dtype=torch.float32):
    """Pack finite CUDA weights as UINT8 with one scale per row and group."""
    _validate(weight, scale_dtype)
    width = group_width(weight.shape[1], group_size)
    if not weight.is_cuda or torch.version.cuda is None:
        raise ValueError("Triton quantization requires NVIDIA CUDA")
    from .quant_kernel import pack

    with torch.cuda.device(weight.device):
        return pack(weight, width, scale_dtype)


def check_packed(packed, scales, k, group_size):
    if k < 1 or packed.ndim != 2 or not packed.shape[0] or packed.dtype != torch.uint8:
        raise ValueError("Expected nonempty UINT8 packed weights")
    n = packed.shape[0]
    width = group_width(k, group_size)
    if packed.shape[1] != (k + 1) // 2 or scales.shape != (n, (k + width - 1) // width):
        raise ValueError("Invalid packed weight or scale shape")
    if scales.dtype not in (torch.float32, torch.float16) or scales.device != packed.device:
        raise ValueError("Scales must be FP32 or FP16 on the packed weights device")
    return width


def dequantize(packed, scales, in_features=None, group_size=None):
    """Restore FP32 weights. Supply in_features for odd widths."""
    k = 2 * packed.shape[1] if in_features is None and packed.ndim == 2 else in_features
    width = check_packed(packed, scales, k or 0, group_size)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[:, :k]
    return (codes.float() - 8) * scales[:, torch.arange(k, device=packed.device) // width].float()
