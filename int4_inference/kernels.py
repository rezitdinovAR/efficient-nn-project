"""Triton kernels, imported lazily by the CUDA entry points."""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda.libdevice import rint


@tr.jit
def _pack(w, packed, scales, K: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
          G: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr, HALF: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    k = group * G + tl.arange(0, BLOCK)
    values = tl.load(w + row * S0 + k * S1, (k < K) & (k < (group + 1) * G), 0).to(tl.float32)
    maximum = tl.max(tl.abs(values), 0)
    scale = tl.div_rn(maximum, 7.)
    if HALF:
        scale = tl.minimum(tl.maximum(scale, 5.960464477539063e-8), 65504.).to(tl.float16).to(tl.float32)
    else:
        scale = tl.maximum(scale, tl.full((), 1.401298464324817e-45, tl.float32))
    scale = tl.where(maximum > 0, scale, 1.)
    tl.store(scales + row * GROUPS + group, scale)
    code = (tl.clamp(rint(tl.div_rn(values, scale)), -7., 7.) + 8).to(tl.int32)
    lo, hi = tl.split(tl.reshape(code, (BLOCK // 2, 2)))
    p = group * (G // 2) + tl.arange(0, BLOCK // 2)
    tl.store(packed + row * tl.cdiv(K, 2) + p, lo | (hi << 4),
             (p < tl.cdiv(K, 2)) & (p < group * (G // 2) + tl.cdiv(G, 2)))


def pack(w, width, scale_dtype):
    n, k = w.shape
    groups = tr.cdiv(k, width)
    packed = torch.empty((n, tr.cdiv(k, 2)), device=w.device, dtype=torch.uint8)
    scales = torch.empty((n, groups), device=w.device, dtype=scale_dtype)
    tile = max(2, tr.next_power_of_2(min(width, k)))
    _pack[(n, groups)](w, packed, scales, k, *w.stride(), width, groups, tile, scale_dtype == torch.float16)
    return packed, scales


@tr.jit
def _gemv(x, w, scales, y, K: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, K // 2)
    a0, a1 = tl.split(tl.reshape(tl.load(x + tl.arange(0, K)), (K // 2, 2)))
    packed = tl.load(w + n * (K // 2) + k)
    scale = tl.load(scales + n * (K // 64) + k // 32).to(tl.float32)
    lo = (packed & 15).to(tl.float32) - 8
    hi = (packed >> 4).to(tl.float32) - 8
    partial = (a0.to(tl.float32) * lo + a1.to(tl.float32) * hi) * scale
    tl.store(y + n, tl.sum(partial, 0))


CONFIGS = [
    tr.Config(dict(BM=16, BN=32, BK=32, ORDER=1), num_warps=4, num_stages=2),
    tr.Config(dict(BM=16, BN=64, BK=64, ORDER=8), num_warps=4, num_stages=2),
    tr.Config(dict(BM=32, BN=64, BK=64, ORDER=1), num_warps=4, num_stages=3),
    tr.Config(dict(BM=64, BN=128, BK=64, ORDER=8), num_warps=4, num_stages=3),
    tr.Config(dict(BM=32, BN=128, BK=128, ORDER=8), num_warps=8, num_stages=4),
]


@tr.jit
def _gemm(x, w, s, y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          X0: tl.constexpr, X1: tl.constexpr, W0: tl.constexpr, W1: tl.constexpr,
          G: tl.constexpr, MODE: tl.constexpr, PRE: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ORDER: tl.constexpr):
    pid = tl.program_id(0)
    mt, nt = tl.cdiv(M, BM), tl.cdiv(N, BN)
    start = pid // (ORDER * nt) * ORDER
    count = tl.minimum(mt - start, ORDER)
    index = pid % (ORDER * nt)
    m = (start + index % count) * BM + tl.arange(0, BM)
    n = index // count * BN + tl.arange(0, BN)
    if G > 0 and MODE == 2:
        STEP: tl.constexpr = G
    else:
        STEP: tl.constexpr = BK
    k = tl.arange(0, STEP)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.cdiv(K, STEP)):
        kk = tile * STEP + k
        a = tl.load(x + m[:, None] * X0 + kk[None, :] * X1,
                    (m[:, None] < M) & (kk[None, :] < K), 0)
        if MODE == 0:
            b = tl.load(w + n[:, None] * W0 + kk[None, :] * W1,
                        (n[:, None] < N) & (kk[None, :] < K), 0)
        else:
            kp = tile * (STEP // 2) + tl.arange(0, STEP // 2)
            # Both nibbles of 0x88 decode to zero.
            packed = tl.load(w + n[:, None] * W0 + kp[None, :] * W1,
                             (n[:, None] < N) & (kp[None, :] < tl.cdiv(K, 2)), 0x88)
            code = tl.reshape(tl.join(packed & 15, packed >> 4), (BN, STEP)).to(tl.int16) - 8
            b = code.to(a.dtype)
        if MODE == 2:
            scale = tl.load(s + n * tl.cdiv(K, G) + tile, n < N, 0).to(tl.float32)
            if PRE:
                acc = tl.dot(a, tl.trans((code.to(tl.float32) * scale[:, None]).to(a.dtype)), acc)
            else:
                acc += tl.dot(a, tl.trans(b)) * scale[None, :]
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    if MODE == 1:
        acc *= tl.load(s + n, n < N, 0).to(tl.float32)[None, :]
    tl.store(y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


_tuned_gemm = tr.autotune(configs=CONFIGS, key=["M", "N", "K", "G", "MODE", "PRE"],
                          cache_results=True)(_gemm)


def gemm(x, w, scales=None, group_size=None, pre_scale=False, *, tune=False, config=None):
    m, k = x.shape
    n = w.shape[0]
    result = x.new_empty((m, n))
    if (m == 1 and group_size == 64 and not tune and not pre_scale and
            k in (2048, 8192) and x.is_contiguous() and w.is_contiguous()):
        _gemv[(n,)](x, w, scales, result, k, num_warps=4)
        return result
    mode = 0 if scales is None else 1 if group_size is None else 2
    grid = lambda meta: (tr.cdiv(m, meta["BM"]) * tr.cdiv(n, meta["BN"]),)
    args = (x, w, x if scales is None else scales, result, m, n, k, *x.stride(), *w.stride(),
            group_size or 0, mode, pre_scale)
    if tune:
        _tuned_gemm[grid](*args)
    else:
        cfg = CONFIGS[config if config is not None else (1 if m <= 32 else 2)]
        _gemm[grid](*args, **cfg.all_kwargs())
    return result
