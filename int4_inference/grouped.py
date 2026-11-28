import torch
import triton
import triton.language as tl


@triton.jit
def _grouped(x, q, s, y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             G: tl.constexpr, PRE_SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, G)
    acc = tl.zeros((BM, BN), tl.float32)
    for group in range(tl.cdiv(K, G)):
        kk = group * G + k
        a = tl.load(x + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        p = tl.load(q + n[:, None] * tl.cdiv(K, 2) + kk[None, :] // 2,
                    (n[:, None] < N) & (kk[None, :] < K), 0)
        code = ((p.to(tl.int32) >> ((kk[None, :] % 2) * 4)) & 15) - 8
        scale = tl.load(s + n * tl.cdiv(K, G) + group, n < N, 0)
        if PRE_SCALE:
            weight = (code.to(tl.float32) * scale[:, None]).to(a.dtype)
            acc = tl.dot(a, tl.trans(weight), acc)
        else:
            partial = tl.dot(a, tl.trans(code.to(a.dtype)))
            acc += partial * scale[None, :]
    tl.store(y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def group_matmul(x, packed, scales, group_size=128, pre_scale=False):
    if x.ndim != 2 or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_cuda:
        raise ValueError('Expected CUDA FP16/BF16 matrix')
    m, k = x.shape
    if not m or not k or group_size not in (64, 128):
        raise ValueError('Expected nonempty input and group size 64 or 128')
    if packed.ndim != 2:
        raise ValueError('Invalid packed weights or scales')
    n = packed.shape[0]
    if (not n or packed.shape[1] != (k + 1) // 2 or packed.dtype != torch.uint8
            or scales.shape != (n, triton.cdiv(k, group_size)) or scales.dtype != torch.float32
            or packed.device != x.device or scales.device != x.device):
        raise ValueError('Invalid packed weights or scales')
    x, packed, scales = x.contiguous(), packed.contiguous(), scales.contiguous()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _grouped[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        x, packed, scales, out, m, n, k, group_size, pre_scale, 32, 64, num_warps=4)
    return out
