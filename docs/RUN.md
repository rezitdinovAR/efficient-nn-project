# Запуск экспериментов

Выбрать GPU в меню среды выполнения и выполнить команды из корня проекта. H100 нужен для сравнения BF16 из постановки. T4 доступен как отдельный эксперимент FP16. Для T4 используется изолированная среда с Triton 3.2.0, поскольку актуальная ветка Triton указывает поддержку NVIDIA с compute capability 8.0. [Совместимость Triton](https://github.com/triton-lang/triton#compatibility) · [Triton 3.2](https://github.com/triton-lang/triton/tree/v3.2.0#compatibility) · [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)

Для запуска в браузере откройте [ноутбук Colab](../notebooks/Colab.ipynb). Первая ячейка принимает архив `w4a16-colab.zip`, последняя выгружает результаты.

Собрать архив из коммита ветки можно командой `git archive --format=zip --output=w4a16-colab.zip HEAD`.

### H100

```bash
nvidia-smi
python -m pip install -r requirements-colab.txt
python -m scripts.check_env
python -m unittest discover -s tests -v
python benchmark.py all --output results/h100-reproduction
```

Используется уже установленная в Colab пара CUDA PyTorch и Triton. Версии и модель GPU пишутся в `environment.json`.

### T4

```bash
python -m venv .venv-t4
.venv-t4/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv-t4/bin/python -m pip install -r requirements-colab.txt
.venv-t4/bin/python -m scripts.check_env
.venv-t4/bin/python -m unittest discover -s tests -v
.venv-t4/bin/python benchmark.py all --dtype fp16 --output results/t4-fp16
```

Для среды T4 нужен Python с совместимыми пакетами, например 3.11 или 3.12. Сравнивайте скорость с 16-битным бейзлайном той же платформы.

## Выходные файлы

- `matmul.csv` содержит 12 замеров с медианой, квантилями 20% и 80%, ошибкой и размерами буферов.
- `wikitext2.json` содержит PPL, скорость прямого прохода и пиковую выделенную память. Обе версии модели получают одинаковые непересекающиеся окна.
- `environment.json` содержит сведения о GPU и версиях CUDA, PyTorch и Triton.

Для быстрой проверки модели запустите `python benchmark.py model --max-windows 2 --output results/smoke-reproduction`. Для полного прогона уберите `--max-windows`. При необходимости укажите версии входных данных через `--revision` и `--dataset-revision`.

Для каждого прогона выбирайте новый каталог `--output`. [Полный сохранённый прогон](../results/h100-bf16) · [Отчёт](REPORT.md)

## Контрольные эксперименты

На свободной H100 сначала запустите `python benchmark.py model --max-windows 2 --output results/h100-controls/check`, затем полный `python benchmark.py all --groups --output results/h100-controls/full-run`. Вывод тестов CUDA сохраните отдельно: `python -m unittest discover -s tests -v > results/h100-controls/cuda-tests.txt 2>&1`.

`matmul.csv` включает три режима: BF16, PyTorch-распаковку и деквантизацию в BF16 с GEMM внутри одного замера, и слитый Triton W4A16. Оба INT4-пути используют общие упакованные веса и масштабы; их ошибки сравниваются с общим FP32-эталоном. Раздельный путь округляет веса до BF16, слитый применяет масштаб после накопления. Поэтому разница также включает реализацию распаковки PyTorch и округление, а не только эффект слияния.

`wikitext2.json` содержит три варианта на одних окнах и сравнение логитов первых двух окон. `grouped.json` описывает групповой INT4 с группой 128 и подбором клиппинга по ошибке весов; оценка PPL выполняется через BF16-слои. Размеры групповых весов и масштабов рассчитаны для упакованного формата, а скорость группового Triton-ядра не измеряется. При нагрузке соседних процессов времена нельзя использовать для итогового сравнения.

Отдельно `python -m scripts.bench_grouped` измеряет два экспериментальных групповых Triton-ядра без клиппинга и проверяет их против общего FP32-эталона, а также измеряет построчное ядро на тех же исходных весах и активациях. Скрипт создаёт каталог `results/h100-controls/grouped-paired` и не перезаписывает его.

Интерфейс `group_matmul` принимает CUDA-матрицу FP16/BF16, упакованные INT4-коды и FP32-масштабы на группы 64 или 128. Нечётная ширина и неполная последняя группа поддерживаются; `pre_scale=True` округляет масштабированные веса до типа активаций перед умножением, а `False` масштабирует частичные суммы FP32.
