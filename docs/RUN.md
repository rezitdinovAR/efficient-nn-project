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
