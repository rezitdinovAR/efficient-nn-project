"""Triton-ядра: квантизация BF16/FP16 -> INT4 и умножение Y = X @ dequant(W)^T.

Формат (симметричный, шкала FP32 на группу из G весов строки):
    scale = max|w| / 7
    q     = round(w / scale)            # целое в [-7, 7], округление к ближайшему чётному
    byte  = (q0 + 8) | (q1 + 8) << 4    # два соседних веса в одном uint8
Шкала на строку — частный случай G = K.
"""
from functools import lru_cache
from zlib import crc32

import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda.libdevice import rint


# ---------------------------------------------------------------- квантизация

@tr.jit
def _pack(w, packed, scales, K: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
          G: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    # Одна программа = одна группа одной строки: веса читаются из памяти один раз.
    row, group = tl.program_id(0), tl.program_id(1)
    k = group * G + tl.arange(0, BLOCK)
    values = tl.load(w + row * S0 + k * S1, (k < K) & (k < (group + 1) * G), 0).to(tl.float32)

    # 1. Шкала группы; нулевая группа получает шкалу 1.
    maximum = tl.max(tl.abs(values), 0)
    scale = tl.maximum(tl.div_rn(maximum, 7.), tl.full((), 1.401298464324817e-45, tl.float32))
    scale = tl.where(maximum > 0, scale, 1.)
    tl.store(scales + row * GROUPS + group, scale)

    # 2. Округление и сдвиг в беззнаковый диапазон [1, 15].
    code = (tl.clamp(rint(tl.div_rn(values, scale)), -7., 7.) + 8).to(tl.int32)

    # 3. Упаковка: чётный вес в младшие 4 бита, нечётный в старшие.
    lo, hi = tl.split(tl.reshape(code, (BLOCK // 2, 2)))
    p = group * (G // 2) + tl.arange(0, BLOCK // 2)
    tl.store(packed + row * tl.cdiv(K, 2) + p, lo | (hi << 4),
             (p < tl.cdiv(K, 2)) & (p < group * (G // 2) + tl.cdiv(G, 2)))


def pack(w, width):
    """w [N, K] -> packed uint8 [N, ceil(K/2)] и scales FP32 [N, ceil(K/width)]."""
    n, k = w.shape
    groups = tr.cdiv(k, width)
    packed = torch.empty((n, tr.cdiv(k, 2)), device=w.device, dtype=torch.uint8)
    scales = torch.empty((n, groups), device=w.device, dtype=torch.float32)
    tile = max(2, tr.next_power_of_2(min(width, k)))
    _pack[(n, groups)](w, packed, scales, k, *w.stride(), width, groups, tile)
    return packed, scales


# ---------------------------------------------------------------- умножение

@tr.jit
def _gemv(x, w, scales, y, K: tl.constexpr, G: tl.constexpr, CHANNEL: tl.constexpr):
    # Генерация (M = 1): одна программа = один выходной канал, вся строка W за один проход.
    n = tl.program_id(0)
    k = tl.arange(0, K // 2)
    a0, a1 = tl.split(tl.reshape(tl.load(x + tl.arange(0, K)), (K // 2, 2)))
    packed = tl.load(w + n * (K // 2) + k)
    lo = (packed & 15).to(tl.float32) - 8
    hi = (packed >> 4).to(tl.float32) - 8
    partial = a0.to(tl.float32) * lo + a1.to(tl.float32) * hi
    if CHANNEL:
        result = tl.sum(partial, 0) * tl.load(scales + n)
    else:
        result = tl.sum(partial * tl.load(scales + n * (K // G) + k // (G // 2)), 0)
    tl.store(y + n, result)


# Тайл выхода BM x BN, шаг по K (при шкале на строку), порядок обхода тайлов и ресурсы.
CONFIGS = [
    tr.Config(dict(BM=bm, BN=bn, BK=64, ORDER=order), num_warps=warps, num_stages=stages)
    for bm, bn, order, warps, stages in (
        (16, 32, 1, 4, 2), (16, 64, 8, 4, 2), (16, 128, 1, 4, 3), (32, 32, 1, 4, 3),
        (32, 64, 1, 4, 3), (32, 128, 8, 8, 4), (64, 64, 8, 4, 3), (64, 128, 8, 4, 3),
        (64, 128, 8, 8, 3), (128, 64, 8, 4, 3), (128, 64, 8, 8, 4), (128, 128, 8, 8, 3),
        (128, 128, 8, 8, 4),
    )
]


@tr.jit
def _gemm(x, w, s, y, M, M_BUCKET: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          X0: tl.constexpr, X1: tl.constexpr, W0: tl.constexpr, W1: tl.constexpr,
          G: tl.constexpr, GPU: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ORDER: tl.constexpr):
    # 1. Какой тайл выхода [BM строк X] x [BN строк W] считает эта программа.
    #    ORDER > 1 обходит тайлы полосами, чтобы соседние программы делили данные в L2.
    pid = tl.program_id(0)
    mt, nt = tl.cdiv(M, BM), tl.cdiv(N, BN)
    start = pid // (ORDER * nt) * ORDER
    count = tl.minimum(mt - start, ORDER)
    index = pid % (ORDER * nt)
    m = (start + index % count) * BM + tl.arange(0, BM)
    n = index // count * BN + tl.arange(0, BN)
    # Строки за краем читают последнюю настоящую строку; лишнее отбрасывает маска записи.
    mm = tl.minimum(m, M - 1)
    nn = tl.minimum(n, N - 1)

    # 2. Шаг по K. При группах он равен группе: внутри шага шкала одна (G = 0 — шкала на строку).
    if G > 0:
        STEP: tl.constexpr = G
    else:
        STEP: tl.constexpr = BK
    k = tl.arange(0, STEP)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.cdiv(K, STEP)):
        # 3. Загрузка активаций [BM, STEP] и STEP/2 байт на строку W.
        #    Если K делится на шаг (все слои Llama), маски по K не нужны.
        kk = tile * STEP + k
        kp = tile * (STEP // 2) + tl.arange(0, STEP // 2)
        if K % STEP == 0:
            a = tl.load(x + mm[:, None] * X0 + kk[None, :] * X1)
            packed = tl.load(w + nn[:, None] * W0 + kp[None, :] * W1)
        else:
            a = tl.load(x + mm[:, None] * X0 + kk[None, :] * X1, kk[None, :] < K, 0)
            # Обе половины 0x88 распаковываются в ноль.
            packed = tl.load(w + nn[:, None] * W0 + kp[None, :] * W1, kp[None, :] < tl.cdiv(K, 2), 0x88)
        # 4. Распаковка в целые коды [-8, 7]; в 16 битах они точны.
        b = (tl.reshape(tl.join(packed & 15, packed >> 4), (BN, STEP)).to(tl.int16) - 8).to(a.dtype)
        # 5. Тензорные ядра, накопление в FP32; сумма группы умножается на её шкалу.
        if G > 0:
            acc += tl.dot(a, tl.trans(b)) * tl.load(s + nn * tl.cdiv(K, G) + tile)[None, :]
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    # 6. Шкала на строку применяется один раз, после всей суммы по K.
    if G == 0:
        acc *= tl.load(s + nn)[None, :]
    tl.store(y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


# Перебор один раз на «корзину» M (степень двойки), форму, раскладку и модель GPU:
# новые длины промпта не запускают новый перебор, а Triton кеширует его и на диске.
_tuned = tr.autotune(configs=CONFIGS, key=["M_BUCKET", "N", "K", "X0", "X1", "W0", "W1", "G", "GPU"],
                     cache_results=True)(_gemm)
# Найденные конфигурации; после перебора вызов идёт мимо автотюнера.
_best = {}


@lru_cache
def _gpu_id(device):
    return crc32(torch.cuda.get_device_name(device).encode()) & 0x7FFFFFFF


def gemm(x, w, scales, group_size):
    m, k = x.shape
    n = w.shape[0]
    result = x.new_empty((m, n))
    width = group_size or k
    if (m == 1 and 64 <= k <= 8192 and not k & (k - 1) and width <= k
            and x.is_contiguous() and w.is_contiguous()):
        _gemv[(n,)](x, w, scales, result, k, width, group_size is None, num_warps=4)
        return result
    bucket = tr.next_power_of_2(m)
    args = (x, w, scales, result, m, bucket, n, k, *x.stride(), *w.stride(),
            group_size or 0, _gpu_id(x.device))
    key = (x.device, x.dtype, bucket, n, k, *x.stride(), *w.stride(), group_size)
    cfg = _best.get(key)
    if cfg is None:
        _tuned[lambda meta: (tr.cdiv(m, meta["BM"]) * tr.cdiv(n, meta["BN"]),)](*args)
        _best[key] = _tuned.best_config
    else:
        _gemm[(tr.cdiv(m, cfg.kwargs["BM"]) * tr.cdiv(n, cfg.kwargs["BN"]),)](*args, **cfg.all_kwargs())
    return result
