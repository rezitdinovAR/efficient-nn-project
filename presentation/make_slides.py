import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader((ROOT / 'results/h100-bf16/matmul.csv').open()))


def slide(title, text):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(.06, .91, title, fontsize=27, weight='bold')
    fig.text(.08, .78, text, fontsize=19, va='top', linespacing=1.7)
    return fig


with PdfPages(ROOT / 'presentation/slides.pdf') as pdf:
    fig = slide('W4A16: память, скорость и качество',
                'Llama-3.2-1B-Instruct · NVIDIA H100\n\nМеньше весов в VRAM и меньше байтов при чтении.\nПроверяем цену экономии: задержку и качество.\n\nINT4-веса, BF16-активации\n112 проекций внимания и MLP\nЭмбеддинги и lm_head остаются BF16')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('План работы и инструменты',
                '1. Упаковать FP16-веса в INT4 и реализовать GEMM в Triton.\n'
                '2. Сверить результат с PyTorch и замерить 12 конфигураций.\n'
                '3. Заменить проекции Llama через Transformers.\n'
                '4. Оценить PPL на WikiText-2 через Hugging Face Datasets.\n'
                '5. Сравнить схемы масштабирования и сохранить артефакты.\n\n'
                'Docker Compose задаёт окружение, GPU и каталог результатов.')
    pdf.savefig(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set(xlim=(0, 10), ylim=(0, 7)); ax.axis('off')
    ax.text(.4, 6.4, 'Два ядра: упаковка и умножение', fontsize=27, weight='bold')
    for y, title, boxes in (
        (4.7, '1. Упаковка', ['Веса\nBF16 / FP16', 'Максимум\nи FP32 масштаб', 'INT4 коды', '2 кода\nв байте']),
        (2.3, '2. W4A16 GEMM', ['Активации BF16\n+ INT4 веса', 'Распаковка\nблока', 'Накопление\nпроизведений', 'Масштаб строки\n→ BF16']),
    ):
        ax.text(.4, y + .75, title, fontsize=19, weight='bold')
        for i, label in enumerate(boxes):
            x = .45 + i * 2.45
            ax.text(x + .9, y, label, ha='center', va='center', fontsize=14,
                    bbox=dict(boxstyle='round,pad=.5', facecolor='#eaf1fa', edgecolor='#3668a8'))
            if i < 3:
                ax.annotate('', xy=(x + 2.35, y), xytext=(x + 1.85, y),
                            arrowprops=dict(arrowstyle='->', color='#3668a8', lw=2))
    pdf.savefig(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    labels = [f"{r['n']}×{r['k']}\n{r['m']}" for r in rows]
    ax.bar(range(len(rows)), [float(r['w4_ms']) / float(r['w16_ms']) for r in rows], color='#3668a8')
    ax.axhline(1, color='black', linewidth=1)
    ax.set_ylabel('Время W4A16 / BF16', fontsize=16)
    ax.set_title('H100: все 12 исходных замеров', fontsize=22)
    ax.set_xticks(range(len(rows)), labels, rotation=45, ha='right', fontsize=11)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_xlabel('Форма весов N×K и число токенов M', fontsize=14)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    fig = slide('Полная модель: исходный прогон',
                'Метрика                         BF16                 W4A16\n'
                'Параметры и буферы       2,47 ГБ             1,01 ГБ\n'
                'Forward, тыс. токенов/с    105,2                 35,5\n'
                'Оценка с loss, с                  330,6               333,5\n'
                'WikiText-2 PPL                    13,16                 37,34\n\n'
                '141 окно × 2048 токенов; 288 627 предсказаний')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('Контроль качества: полный WikiText-2',
                'BF16: 13,157 PPL\n'
                'W4A16: 37,345 · те же INT4-веса в BF16: 37,328\n'
                '141 окно, 288 627 предсказаний\n\n'
                'Потеря качества главным образом связана с заменой весов.\n'
                'Группы 128: 17,060 · с клиппингом: 16,776 PPL.')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('Ограничения и вывод',
                'Память параметров и буферов снижена на 59%.\n'
                'На измеренных формах W4A16 медленнее BF16.\n'
                'На полном корпусе PPL двух INT4-путей близки.\n\n'
                'Замеры относятся к конкретному ядру и H100.\n'
                'Скорость по одному токену не измерялась.\n'
                'Замеры раздельного GEMM на занятой GPU предварительные.')
    pdf.savefig(fig); plt.close(fig)

    fig = slide('Что проверять дальше',
                'Качество: подключить групповое ядро к полной модели.\n'
                'Сравнить масштаб на группу с GPTQ и AWQ на одном корпусе.\n\n'
                'Скорость: профилировать распаковку и загрузки на свободной H100.\n'
                'Сравнить тайлы и раскладку весов с подходом MARLIN.\n'
                'Раздельно измерить prefill и декодирование с KV-кешем.')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('Приложение: GPTQ и AWQ',
                'GPTQ · Frantar и др., ICLR 2023 · arXiv:2210.17323\n'
                'Подбирает низкобитные веса по ошибке выхода слоя.\n'
                'Приближённый гессиан помогает компенсировать ошибки округления.\n\n'
                'AWQ · Lin и др., MLSys 2024 · arXiv:2306.00978\n'
                'Статистика активаций выделяет чувствительные каналы.\n'
                'Согласованное масштабирование каналов защищает их при округлении.')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('Приложение: MARLIN',
                'Frantar и др., 2024 · arXiv:2408.11743\n'
                'Цель: сохранить выигрыш W4A16 при батчевой генерации.\n'
                'Специальная раскладка весов, асинхронные загрузки и конвейер\n'
                'помогают перекрывать перенос данных и вычисления.\n\n'
                'В статье измеряется авторегрессионный инференс.\n'
                'У нас M = 128, 512, 2048 строк входа в отдельном GEMM.')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('Приложение: размер групп и клиппинг',
                'WikiText-2                               Без клиппинга     С клиппингом\n'
                'Группа 128                               17,060                   16,776\n'
                'Группа 64                                 16,130                   16,180\n\n'
                'Здесь PPL измерена на восстановленных BF16-весах.\n'
                'Меньшая группа снизила PPL. Выбор порога по MSE весов\n'
                'для группы 64 слегка повысил PPL.')
    pdf.savefig(fig); plt.close(fig)
    fig = slide('Приложение: воспроизведение',
                'Docker Compose: проверка CUDA, 7 тестов и benchmark.py all.\n'
                'CSV: 12 конфигураций GEMM, квантили, память и ошибка.\n'
                'JSON: PPL, throughput, версии окружения и ревизии входов.\n\n'
                'На H100 проверили Compose с установленными CUDA-пакетами.\n'
                'Команды чистой сборки, запуска и сравнения есть в README.')
    pdf.savefig(fig); plt.close(fig)
