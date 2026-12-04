"""Triton-ядро квантизации: BF16/FP16 -> INT4, два кода в одном байте.

Схема (симметричная, одна шкала на группу из G весов строки):
    scale = max|w| / 7
    q     = round(w / scale)            # целое в [-7, 7]
    byte  = (q0 + 8) | (q1 + 8) << 4    # два соседних веса в одном uint8
"""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda.libdevice import rint


@tr.jit
def _pack(w, packed, scales, K: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
          G: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr, HALF: tl.constexpr):
    # Одна программа = одна группа одной строки: веса читаются из памяти один раз.
    row, group = tl.program_id(0), tl.program_id(1)
    k = group * G + tl.arange(0, BLOCK)
    values = tl.load(w + row * S0 + k * S1, (k < K) & (k < (group + 1) * G), 0).to(tl.float32)

    # 1. Шкала группы. Для FP16-шкал сразу округляем её до FP16, чтобы делить на то же
    #    число, которое потом будет храниться. Нулевая группа получает шкалу 1.
    maximum = tl.max(tl.abs(values), 0)
    scale = tl.div_rn(maximum, 7.)
    if HALF:
        scale = tl.minimum(tl.maximum(scale, 5.960464477539063e-8), 65504.).to(tl.float16).to(tl.float32)
    else:
        scale = tl.maximum(scale, tl.full((), 1.401298464324817e-45, tl.float32))
    scale = tl.where(maximum > 0, scale, 1.)
    tl.store(scales + row * GROUPS + group, scale)

    # 2. Округление к ближайшему чётному и сдвиг в беззнаковый диапазон [1, 15].
    code = (tl.clamp(rint(tl.div_rn(values, scale)), -7., 7.) + 8).to(tl.int32)

    # 3. Упаковка: чётный вес в младшие 4 бита, нечётный в старшие.
    lo, hi = tl.split(tl.reshape(code, (BLOCK // 2, 2)))
    p = group * (G // 2) + tl.arange(0, BLOCK // 2)
    tl.store(packed + row * tl.cdiv(K, 2) + p, lo | (hi << 4),
             (p < tl.cdiv(K, 2)) & (p < group * (G // 2) + tl.cdiv(G, 2)))


def pack(w, width, scale_dtype):
    """w [N, K] -> packed uint8 [N, ceil(K/2)] и scales [N, ceil(K/width)]."""
    n, k = w.shape
    groups = tr.cdiv(k, width)
    packed = torch.empty((n, tr.cdiv(k, 2)), device=w.device, dtype=torch.uint8)
    scales = torch.empty((n, groups), device=w.device, dtype=scale_dtype)
    tile = max(2, tr.next_power_of_2(min(width, k)))
    _pack[(n, groups)](w, packed, scales, k, *w.stride(), width, groups, tile, scale_dtype == torch.float16)
    return packed, scales
