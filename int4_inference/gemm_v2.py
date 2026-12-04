"""Ядра умножения v2. Та же арифметика, что в gemm_v1.py, отличается выбор тайлов.

Что изменилось по сравнению с v1:
- модель сама перебирает 13 конфигураций тайлов и запоминает лучшую;
- M передаётся как обычный аргумент, а перебор делается один раз на «корзину» M
  (степень двойки), поэтому новые длины промпта не запускают новый перебор и компиляцию;
- если K делится на шаг, проверки границ по K выключаются при компиляции;
- конфигурации до 128x128 (у v1 максимум 64x128);
- GEMV для одного токена работает для любой группы и для шкалы на строку.
"""
from functools import lru_cache
from zlib import crc32

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _gemv(x, w, scales, y, K: tl.constexpr, G: tl.constexpr, CHANNEL: tl.constexpr):
    # Генерация (M=1): одна программа = один выходной канал, вся строка W за один проход.
    n = tl.program_id(0)
    k = tl.arange(0, K // 2)
    a0, a1 = tl.split(tl.reshape(tl.load(x + tl.arange(0, K)), (K // 2, 2)))
    packed = tl.load(w + n * (K // 2) + k)
    lo = (packed & 15).to(tl.float32) - 8
    hi = (packed >> 4).to(tl.float32) - 8
    partial = a0.to(tl.float32) * lo + a1.to(tl.float32) * hi
    if CHANNEL:
        result = tl.sum(partial, 0) * tl.load(scales + n).to(tl.float32)
    else:
        scale = tl.load(scales + n * (K // G) + k // (G // 2)).to(tl.float32)
        result = tl.sum(partial * scale, 0)
    tl.store(y + n, result)


CONFIGS = [
    tr.Config(dict(BM=bm, BN=bn, BK=64, ORDER=order), num_warps=warps, num_stages=stages)
    for bm, bn, order, warps, stages in (
        (16, 32, 1, 4, 2), (16, 64, 8, 4, 2), (16, 128, 1, 4, 3), (32, 32, 1, 4, 3),
        (32, 64, 1, 4, 3), (64, 64, 8, 4, 3), (64, 128, 8, 4, 3), (64, 128, 8, 8, 3),
        (128, 64, 8, 4, 3), (128, 64, 8, 8, 4), (128, 128, 8, 8, 3), (128, 128, 8, 8, 4),
        # Remaining v1 tiles, so that v2 searches a superset for group-wise weights.
        (32, 128, 8, 8, 4),
    )
]


@tr.jit
def _gemm(x, w, s, y, M, M_BUCKET: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          X0: tl.constexpr, X1: tl.constexpr, W0: tl.constexpr, W1: tl.constexpr,
          G: tl.constexpr, MODE: tl.constexpr, PRE: tl.constexpr, GPU: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ORDER: tl.constexpr):
    # Шаги 1–6 те же, что в gemm_v1._gemm; ниже отмечены только отличия.
    pid = tl.program_id(0)
    mt, nt = tl.cdiv(M, BM), tl.cdiv(N, BN)
    start = pid // (ORDER * nt) * ORDER
    count = tl.minimum(mt - start, ORDER)
    index = pid % (ORDER * nt)
    m = (start + index % count) * BM + tl.arange(0, BM)
    n = index // count * BN + tl.arange(0, BN)
    if MODE == 2:
        STEP: tl.constexpr = G
    else:
        STEP: tl.constexpr = BK
    # Отличие: строки за краем матрицы читают последнюю настоящую строку вместо маски;
    # лишние результаты отбрасывает маска при записи.
    # Out-of-range rows read a valid row; the masked store discards them.
    mm = tl.minimum(m, M - 1)
    nn = tl.minimum(n, N - 1)
    k = tl.arange(0, STEP)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.cdiv(K, STEP)):
        kk = tile * STEP + k
        kp = tile * (STEP // 2) + tl.arange(0, STEP // 2)
        # Отличие: при K, кратном шагу (все слои Llama), загрузки идут без масок.
        if K % STEP == 0:
            a = tl.load(x + mm[:, None] * X0 + kk[None, :] * X1)
            if MODE == 0:
                b = tl.load(w + nn[:, None] * W0 + kk[None, :] * W1)
            else:
                packed = tl.load(w + nn[:, None] * W0 + kp[None, :] * W1)
        else:
            a = tl.load(x + mm[:, None] * X0 + kk[None, :] * X1, kk[None, :] < K, 0)
            if MODE == 0:
                b = tl.load(w + nn[:, None] * W0 + kk[None, :] * W1, kk[None, :] < K, 0)
            else:
                packed = tl.load(w + nn[:, None] * W0 + kp[None, :] * W1,
                                 kp[None, :] < tl.cdiv(K, 2), 0x88)
        if MODE != 0:
            code = tl.reshape(tl.join(packed & 15, packed >> 4), (BN, STEP)).to(tl.int16) - 8
            b = code.to(a.dtype)
        if MODE == 2:
            scale = tl.load(s + nn * tl.cdiv(K, G) + tile).to(tl.float32)
            if PRE:
                acc = tl.dot(a, tl.trans((code.to(tl.float32) * scale[:, None]).to(a.dtype)), acc)
            else:
                acc += tl.dot(a, tl.trans(b)) * scale[None, :]
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    if MODE == 1:
        acc *= tl.load(s + nn).to(tl.float32)[None, :]
    tl.store(y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


# Layout and GPU model are part of the key: Triton also reloads results from disk.
_tuned = tr.autotune(configs=CONFIGS, key=["M_BUCKET", "N", "K", "X0", "X1", "W0", "W1",
                                           "G", "MODE", "PRE", "GPU"], cache_results=True)(_gemm)
# Best configs found by the search; skips the autotuner's per-call bookkeeping afterwards.
_best = {}


@lru_cache
def _gpu_id(device):
    return crc32(torch.cuda.get_device_name(device).encode()) & 0x7FFFFFFF


def gemm(x, w, scales=None, group_size=None, pre_scale=False, **_):
    """Always autotuned: one search per (bucket of M, N, K, group, scaling mode)."""
    m, k = x.shape
    n = w.shape[0]
    result = x.new_empty((m, n))
    width = group_size or k
    if (scales is not None and m == 1 and not pre_scale and 64 <= k <= 8192 and not k & (k - 1) and
            width <= k and x.is_contiguous() and w.is_contiguous()):
        _gemv[(n,)](x, w, scales, result, k, width, group_size is None, num_warps=4)
        return result
    mode = 0 if scales is None else 1 if group_size is None else 2
    bucket = tr.next_power_of_2(m)
    args = (x, w, x if scales is None else scales, result, m, bucket, n, k,
            *x.stride(), *w.stride(), group_size or 0, mode, pre_scale, _gpu_id(x.device))
    key = (x.device, x.dtype, None if scales is None else scales.dtype,
           bucket, n, k, *x.stride(), *w.stride(), group_size, pre_scale)
    cfg = _best.get(key)
    if cfg is None:
        # Первый вызов для этой формы: перебор конфигураций (медленно, один раз).
        _tuned[lambda meta: (tr.cdiv(m, meta["BM"]) * tr.cdiv(n, meta["BN"]),)](*args)
        _best[key] = _tuned.best_config
    else:
        _gemm[(tr.cdiv(m, cfg.kwargs["BM"]) * tr.cdiv(n, cfg.kwargs["BN"]),)](*args, **cfg.all_kwargs())
    return result
