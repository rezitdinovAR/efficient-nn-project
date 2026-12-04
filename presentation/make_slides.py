"""Собирает presentation/slides.pdf из готовых результатов в results/ (без новых замеров).

Запуск: python presentation/make_slides.py
"""
import csv
import json
from math import exp, log
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
V1, V2, BASE = "#f47230", "#257de0", "#8c8c8c"   # цвета: ядро v1, ядро v2, BF16
INK, MUTED, BOX = "#191919", "#666666", "#eaf1fa"
plt.rcParams.update({"font.size": 14, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def fmt(x, digits=0):
    """Число по-русски: пробел между разрядами, запятая перед дробью."""
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(x):
    return f"{'+' if x >= 0 else '−'}{abs(x) * 100:.0f}%"


# ---------- данные ----------

def speed(files, variant):
    """Средние prefill (128/512/2048) и decode после промпта 512 по нескольким прогонам."""
    rows = [r for f in files for r in read_csv(f) if r["variant"] == variant]
    out = {L: mean(float(r["prefill_tokens_per_second"]) for r in rows if int(r["prompt_length"]) == L)
           for L in (128, 512, 2048)}
    out["decode"] = mean(float(r["decode_tokens_per_second"]) for r in rows if r["prompt_length"] == "512")
    return out


rtx_v1 = [RES / f"rtx4060/v2/model_v1_{i}/inference.csv" for i in (1, 2, 3)]
rtx_v2 = [RES / f"rtx4060/v2/model_v2_{i}/inference.csv" for i in (1, 2, 3)]
SPEED = {
    "H100": {"BF16": speed([RES / "h100/v1/inference.csv"], "baseline"),
             "v1": speed([RES / "h100/v1/inference.csv"], "w4_64"),
             "v2": speed([RES / "h100/v2/inference.csv"], "w4_64")},
    "RTX 4060": {"BF16": speed(rtx_v2, "baseline"),  # как в README: BF16 из тех же прогонов, что v2
                 "v1": speed(rtx_v1, "w4_64"),
                 "v2": speed(rtx_v2, "w4_64")},
}

ppl = json.loads((RES / "h100/v1/wikitext2.json").read_text())["variants"]
ppl_v2 = json.loads((RES / "h100/v2/wikitext2.json").read_text())["variants"]
QUALITY = [("BF16", "baseline"), ("INT4, шкала на строку", "w4_channel"), ("INT4, группы по 64 (G64)", "w4_64"),
           ("INT4, группы по 128", "w4_128"), ("INT4 G64, шкалы FP16", "w4_64_float16")]
max_ppl_gap = max(abs(ppl[k]["perplexity"] - ppl_v2[k]["perplexity"]) for _, k in QUALITY)

gemm = {"H100": read_csv(RES / "h100/v2/matmul.csv"), "RTX 4060": read_csv(RES / "rtx4060/v2/matmul/matmul.csv")}
SHAPES = sorted({(r["n"], r["k"]) for r in gemm["H100"]})
MS = sorted({int(r["m"]) for r in gemm["H100"]})


def speedups(rows, backend, m):
    """Ускорение относительно PyTorch BF16 на всех формах весов при данном M."""
    return [float(r["speedup_vs_torch_16"]) for r in rows if r["backend"] == backend and int(r["m"]) == m]


def geomean(xs):
    return exp(mean(log(x) for x in xs))


g64, base = ppl["w4_64"], ppl["baseline"]
h, r = SPEED["H100"], SPEED["RTX 4060"]
m1_h = speedups(gemm["H100"], "w4_v2", 1)
m1_r = speedups(gemm["RTX 4060"], "w4_v2", 1)
big_h = [b / a for a, b in zip(speedups(gemm["H100"], "w4_default", 2048), speedups(gemm["H100"], "w4_v2", 2048))]


# ---------- оформление ----------

def slide(title, subtitle=None):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(.06, .9, title, fontsize=27, weight="bold", color=INK)
    if subtitle:
        fig.text(.06, .84, subtitle, fontsize=15, color=MUTED)
    return fig


def text_slide(title, text, subtitle=None):
    fig = slide(title, subtitle)
    fig.text(.08, .76, text, fontsize=19, va="top", linespacing=1.65, color=INK)
    return fig


def table(fig, header, rows, xs, y=.72, step=.075, bold=(), left=False, end=None):
    """Простая таблица: первый столбец влево, остальные вправо (или влево при left) по координатам xs."""
    for row_i, row in enumerate([header] + rows):
        yy = y - row_i * step
        for col_i, (cell, x) in enumerate(zip(row, xs)):
            fig.text(x, yy, cell, fontsize=17, ha="left" if col_i == 0 or left else "right", va="center",
                     color=MUTED if row_i == 0 else INK,
                     weight="bold" if row_i == 0 or (row_i - 1, col_i) in bold else "normal")
        if row_i == 0:
            fig.add_artist(plt.Line2D([xs[0], end or xs[-1]], [yy - step / 2] * 2, color="#bbbbbb", lw=1))


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


# ---------- слайды ----------

with PdfPages(ROOT / "presentation/slides.pdf") as pdf:
    save(pdf, text_slide(
        "W4A16: память, скорость и качество",
        "Меньше байтов весов в памяти GPU и при каждом чтении.\n"
        "Проверяем цену экономии: скорость и перплексию.\n\n"
        "INT4-веса, BF16-активации, собственные ядра на Triton\n"
        "112 проекций внимания и MLP заменены на Linear4bit\n"
        "Эмбеддинги, lm_head и KV-кеш остаются BF16",
        "Llama-3.2-1B-Instruct · NVIDIA H100 и GeForce RTX 4060"))

    save(pdf, text_slide(
        "План работы",
        "1. Упаковать BF16/FP16-веса в INT4 ядром Triton: шкала на строку или на группу.\n"
        "2. Слитое умножение W4A16: распаковка в регистрах, без буфера весов.\n"
        "3. Сверить с эталоном PyTorch; 28 замеров GEMM, M = 1…2048.\n"
        "4. Заменить слои Llama, измерить prefill, decode, память и PPL на WikiText-2.\n"
        "5. Ядро v2 с подбором тайлов; сравнить v1 и v2 на H100 и RTX 4060.\n\n"
        "Окружение задаёт Docker-образ; все результаты лежат в results/."))

    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set(xlim=(0, 10), ylim=(0, 7)); ax.axis("off")
    ax.text(.4, 6.4, "Два ядра: упаковка и умножение", fontsize=27, weight="bold", color=INK)
    for y, title, boxes in (
        (4.7, "1. Упаковка", ["Веса\nBF16 / FP16", "max|w| группы\n→ шкала = max/7", "Коды\nq ∈ [−7, 7]", "2 кода q+8\nв одном байте"]),
        (2.3, "2. W4A16 GEMM", ["Активации BF16\n+ байты INT4", "Распаковка\nв регистрах", "tl.dot по группе\nв FP32", "× шкала группы\n→ выход BF16"]),
    ):
        ax.text(.4, y + .75, title, fontsize=19, weight="bold", color=INK)
        for i, label in enumerate(boxes):
            x = .45 + i * 2.45
            ax.text(x + .9, y, label, ha="center", va="center", fontsize=14, color=INK,
                    bbox=dict(boxstyle="round,pad=.5", facecolor=BOX, edgecolor="#3668a8"))
            if i < 3:
                ax.annotate("", xy=(x + 2.35, y), xytext=(x + 1.85, y),
                            arrowprops=dict(arrowstyle="->", color="#3668a8", lw=2))
    ax.text(.4, .9, "Для одного токена (M = 1) работает отдельный GEMV. Деквантизованных весов в памяти нет.",
            fontsize=15, color=MUTED)
    save(pdf, fig)

    fig = slide("Качество и размер модели", "WikiText-2: 141 окно × 2048 токенов, 288 627 предсказаний")
    rows = []
    for name, key in QUALITY:
        v = ppl[key]
        rows.append([name, fmt(v["perplexity"], 2), pct(v["perplexity"] / base["perplexity"] - 1) if key != "baseline" else "—",
                     fmt(v["model_bytes"] / 1e9, 2), fmt(v["peak_allocated_bytes"] / 1e9, 2)])
    table(fig, ["Вариант", "PPL ↓", "к BF16", "Модель, ГБ", "Пик, ГБ"], rows, [.08, .55, .68, .82, .93], bold={(2, 1), (2, 3)})
    loss = lambda key: ppl[key]["perplexity"] / base["perplexity"] - 1
    fig.text(.08, .17, f"G64: модель в {fmt(base['model_bytes'] / g64['model_bytes'], 1)} раза меньше "
             f"({pct(g64['model_bytes'] / base['model_bytes'] - 1)}), PPL {pct(loss('w4_64'))}. "
             f"\nРост PPL в {fmt(loss('w4_channel') / loss('w4_64'), 0)} раз меньше, чем со шкалой на строку.",
             fontsize=17, color=INK, linespacing=1.6)
    fig.text(.08, .08, f"Таблица — H100, ядро v1. У v2 и на RTX 4060 PPL отличается не больше чем на {fmt(max_ppl_gap, 3)}.",
             fontsize=15, color=MUTED)
    save(pdf, fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    fig.subplots_adjust(left=.1, right=.96, top=.78, bottom=.13, wspace=.08)
    fig.text(.06, .9, "Умножение матриц: W4A16 против cuBLAS BF16", fontsize=27, weight="bold", color=INK)
    fig.text(.06, .84, "Линия — среднее геометрическое по 4 формам весов Llama, полоса — от худшей до лучшей формы",
             fontsize=15, color=MUTED)
    for ax, gpu in zip(axes, gemm):
        for backend, color, label in (("w4_default", V1, "v1"), ("w4_v2", V2, "v2")):
            vals = [speedups(gemm[gpu], backend, m) for m in MS]
            ax.fill_between(MS, [min(v) for v in vals], [max(v) for v in vals], color=color, alpha=.15, lw=0)
            ys = [geomean(v) for v in vals]
            ax.plot(MS, ys, "o-", color=color, lw=2, ms=8, mec="white", mew=2, label=f"ядро {label}")
            ax.annotate(label, (MS[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=14, color=INK)
        ax.axhline(1, color=INK, lw=1, ls=":")
        ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
        ax.set_xticks(MS, [str(m) for m in MS])
        ax.set_yticks([.125, .25, .5, 1, 2], ["0,125×", "0,25×", "0,5×", "1×", "2×"])
        ax.set_title(gpu, fontsize=18, color=INK, loc="left")
        ax.set_xlabel("Токенов M")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Ускорение к PyTorch BF16")
    axes[0].text(1.2, 1.08, "быстрее BF16", fontsize=12, color=MUTED)
    axes[0].legend(loc="lower left", frameon=False)
    save(pdf, fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    fig.subplots_adjust(left=.08, right=.97, top=.78, bottom=.13, wspace=.08)
    fig.text(.06, .9, "Полная модель: скорость относительно BF16", fontsize=27, weight="bold", color=INK)
    fig.text(.06, .84, "INT4 G64, batch 1; выше 1 — быстрее BF16. Decode — 127 токенов после промпта 512",
             fontsize=15, color=MUTED)
    keys, names = (128, 512, 2048, "decode"), ("prefill\n128", "prefill\n512", "prefill\n2048", "decode")
    for ax, (gpu, s) in zip(axes, SPEED.items()):
        for off, kernel, color in ((-.2, "v1", V1), (.2, "v2", V2)):
            ys = [s[kernel][k] / s["BF16"][k] for k in keys]
            bars = ax.bar([i + off for i in range(4)], ys, width=.38, color=color, label=f"ядро {kernel}",
                          edgecolor="white", linewidth=2)
            ax.bar_label(bars, [fmt(y, 2) for y in ys], fontsize=12, color=INK, padding=3)
        ax.axhline(1, color=INK, lw=1, ls=":")
        ax.set_xticks(range(4), names)
        ax.set_title(gpu, fontsize=18, color=INK, loc="left")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Скорость INT4 / скорость BF16")
    axes[0].set_ylim(0, 1.35)
    axes[0].legend(loc="upper left", frameon=False)
    save(pdf, fig)

    fig = slide("Чем ядро v2 отличается от v1", "Арифметика та же; отличаются тайлы и проверки границ")
    table(fig, ["", "v1", "v2"], [
        ["Тайл в модели", "16×64 или 32×64 (по M)", "лучший из 13, до 128×128"],
        ["Подбор тайла", "только в бенчмарке", "в модели, раз на диапазон M"],
        ["Ключ кеша подбора", "M", "M, N, K, strides, группа, GPU"],
        ["Проверки границ по K", "на каждой загрузке", "нет, если K делится на шаг"],
        ["GEMV для M = 1", "только G64", "любая группа и шкала на строку"],
    ], [.08, .32, .62], step=.08, left=True, end=.95)
    fig.text(.08, .17, f"GEMM при M = 2048 на H100: v2 быстрее v1 в {fmt(min(big_h), 1)}–{fmt(max(big_h), 1)} раза. "
             "\nВыход тот же: 125 из 126 проверок совпали побитово.", fontsize=17, color=INK, linespacing=1.6)
    fig.text(.08, .08, "Исключение — G32 при M = 1: v2 считает через GEMV, порядок сложения другой (ошибка 0,004).",
             fontsize=15, color=MUTED)
    save(pdf, fig)

    save(pdf, text_slide(
        "Выводы",
        f"• G64 — лучший компромисс: модель {fmt(base['model_bytes'] / 1e9, 2)} → {fmt(g64['model_bytes'] / 1e9, 2)} ГБ, "
        f"PPL {fmt(base['perplexity'], 2)} → {fmt(g64['perplexity'], 2)}.\n"
        f"• Один токен: W4A16 быстрее cuBLAS в {fmt(min(m1_h), 1)}–{fmt(max(m1_h), 1)} раза на H100 "
        f"и в {fmt(min(m1_r), 1)}–{fmt(max(m1_r), 1)} на RTX 4060.\n"
        f"• Генерация всей моделью: на RTX 4060 {pct(r['v2']['decode'] / r['BF16']['decode'] - 1)} к BF16, "
        f"на H100 {pct(h['v2']['decode'] / h['BF16']['decode'] - 1)}.\n"
        f"• Длинный промпт: v2 ускоряет prefill 2048 на {pct(h['v2'][2048] / h['v1'][2048] - 1)} (H100)\n"
        f"   и {pct(r['v2'][2048] / r['v1'][2048] - 1)} (RTX 4060), но на H100 всё ещё медленнее BF16 "
        f"в {fmt(h['BF16'][2048] / h['v2'][2048], 1)} раза.\n\n"
        "Ограничения: H100 была общей (свободно ~6 из 102 ГБ), один прогон на ядро,\n"
        "отличия до ~10% там не значимы. RTX 4060: 3 чередующихся прогона, Windows.\n"
        "Везде batch 1."))

    save(pdf, text_slide(
        "Что проверять дальше",
        "Скорость: профилировать v2 в Nsight Compute на свободной H100,\n"
        "понять, где ядро теряет время при большом M.\n"
        "Сравнить раскладку весов и конвейер загрузок с подходом MARLIN.\n"
        "Измерить генерацию с batch > 1, где W4A16 ближе к пределу арифметики.\n\n"
        "Качество: сравнить G64 с GPTQ и AWQ на тех же окнах WikiText-2."))

    save(pdf, text_slide(
        "Приложение: GPTQ и AWQ",
        "GPTQ · Frantar и др., ICLR 2023 · arXiv:2210.17323\n"
        "Подбирает низкобитные веса по ошибке выхода слоя.\n"
        "Приближённый гессиан помогает компенсировать ошибки округления.\n\n"
        "AWQ · Lin и др., MLSys 2024 · arXiv:2306.00978\n"
        "Статистика активаций выделяет чувствительные каналы.\n"
        "Согласованное масштабирование каналов защищает их при округлении."))

    save(pdf, text_slide(
        "Приложение: MARLIN",
        "Frantar и др., 2024 · arXiv:2408.11743\n"
        "Цель: сохранить выигрыш W4A16 при батчевой генерации.\n"
        "Специальная раскладка весов, асинхронные загрузки и конвейер\n"
        "помогают перекрывать перенос данных и вычисления.\n\n"
        "В статье измеряется авторегрессионный инференс с батчем.\n"
        "У нас batch 1: отдельный GEMM при M = 1…2048 и генерация целой модели."))

    fig = slide("Приложение: скорость модели, токенов в секунду",
                "H100: медиана 5 повторов, один прогон каждого ядра. RTX 4060: среднее трёх прогонов")
    rows = []
    for gpu, s in SPEED.items():
        for kernel, label in (("BF16", "BF16"), ("v1", "G64, ядро v1"), ("v2", "G64, ядро v2")):
            v = s[kernel]
            rows.append([f"{gpu}, {label}", fmt(v[128]), fmt(v[512]), fmt(v[2048]), fmt(v["decode"], 1)])
    table(fig, ["", "Prefill 128", "Prefill 512", "Prefill 2048", "Decode"], rows,
          [.08, .52, .67, .82, .94], step=.08)
    save(pdf, fig)

    save(pdf, text_slide(
        "Приложение: воспроизведение",
        "docker compose pull — готовый образ с ядрами и зависимостями\n"
        "docker compose run --rm int4 python -m unittest discover -s tests   (16 тестов)\n"
        "docker compose run --rm int4 python benchmark.py all --kernel v2 --compare-scales\n\n"
        "CSV: GEMM, квантизация, prefill/decode. JSON: PPL, память, окружение.\n"
        "В environment.json — коммит, GPU, версии пакетов, ревизии модели и датасета.\n"
        "Слайды: python presentation/make_slides.py (только чтение results/)."))
