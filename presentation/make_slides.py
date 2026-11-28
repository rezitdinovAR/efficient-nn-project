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
                'Llama-3.2-1B-Instruct · NVIDIA H100\n\nINT4-веса, BF16-активации\n112 проекций внимания и MLP\nЭмбеддинги и lm_head остаются BF16')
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
