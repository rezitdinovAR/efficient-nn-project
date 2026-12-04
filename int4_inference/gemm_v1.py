"""Ядра умножения v1: Y = X @ dequant(W)^T, X в BF16/FP16, W в INT4.

v1 — первая версия, сохранена для воспроизведения прежних замеров.
Модель всегда берёт одну из двух фиксированных конфигураций тайлов; перебор (`tune=True`)
используется только в бенчмарке. Отличия от v2 описаны в gemm_v2.py.

MODE: 0 — плотные 16-битные веса (Triton-бейзлайн), 1 — INT4 с одной шкалой на строку,
      2 — INT4 с шкалой на группу из G весов.
"""
import triton as tr
import triton.language as tl


@tr.jit
def _gemv(x, w, scales, y, K: tl.constexpr):
    # Генерация (один токен, M=1): одна программа считает один выходной канал n.
    # Работает только для групп по 64 и K = 2048 или 8192.
    n = tl.program_id(0)
    k = tl.arange(0, K // 2)
    a0, a1 = tl.split(tl.reshape(tl.load(x + tl.arange(0, K)), (K // 2, 2)))
    packed = tl.load(w + n * (K // 2) + k)
    scale = tl.load(scales + n * (K // 64) + k // 32).to(tl.float32)
    lo = (packed & 15).to(tl.float32) - 8
    hi = (packed >> 4).to(tl.float32) - 8
    partial = (a0.to(tl.float32) * lo + a1.to(tl.float32) * hi) * scale
    tl.store(y + n, tl.sum(partial, 0))


# Размер тайла выхода BM x BN, шаг по K, порядок обхода тайлов (ORDER) и ресурсы.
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
    # 1. Какой тайл выхода [BM строк X] x [BN строк W] считает эта программа.
    #    ORDER > 1 обходит тайлы полосами, чтобы соседние программы делили данные в L2.
    pid = tl.program_id(0)
    mt, nt = tl.cdiv(M, BM), tl.cdiv(N, BN)
    start = pid // (ORDER * nt) * ORDER
    count = tl.minimum(mt - start, ORDER)
    index = pid % (ORDER * nt)
    m = (start + index % count) * BM + tl.arange(0, BM)
    n = index // count * BN + tl.arange(0, BN)

    # 2. Шаг по K. В групповом режиме шаг равен группе: внутри шага шкала одна.
    if G > 0 and MODE == 2:
        STEP: tl.constexpr = G
    else:
        STEP: tl.constexpr = BK
    k = tl.arange(0, STEP)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.cdiv(K, STEP)):
        # 3. Загрузка куска активаций [BM, STEP].
        kk = tile * STEP + k
        a = tl.load(x + m[:, None] * X0 + kk[None, :] * X1,
                    (m[:, None] < M) & (kk[None, :] < K), 0)
        if MODE == 0:
            b = tl.load(w + n[:, None] * W0 + kk[None, :] * W1,
                        (n[:, None] < N) & (kk[None, :] < K), 0)
        else:
            # 4. Загрузка STEP/2 байт на строку W и распаковка в STEP целых кодов [-8, 7].
            kp = tile * (STEP // 2) + tl.arange(0, STEP // 2)
            # Both nibbles of 0x88 decode to zero.
            packed = tl.load(w + n[:, None] * W0 + kp[None, :] * W1,
                             (n[:, None] < N) & (kp[None, :] < tl.cdiv(K, 2)), 0x88)
            code = tl.reshape(tl.join(packed & 15, packed >> 4), (BN, STEP)).to(tl.int16) - 8
            b = code.to(a.dtype)
        # 5. Умножение на тензорных ядрах с накоплением в FP32.
        if MODE == 2:
            scale = tl.load(s + n * tl.cdiv(K, G) + tile, n < N, 0).to(tl.float32)
            if PRE:
                # pre-scale: сначала восстановить веса в BF16, затем умножить.
                acc = tl.dot(a, tl.trans((code.to(tl.float32) * scale[:, None]).to(a.dtype)), acc)
            else:
                # post-scale (по умолчанию): умножить на целые коды, сумму группы — на шкалу.
                acc += tl.dot(a, tl.trans(b)) * scale[None, :]
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    # 6. Шкала на строку применяется один раз, после всей суммы по K.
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
        # В модели: конфигурация 1 до 32 токенов, иначе конфигурация 2.
        cfg = CONFIGS[config if config is not None else (1 if m <= 32 else 2)]
        _gemm[grid](*args, **cfg.all_kwargs())
    return result
