# INT4-инференс Llama-3.2-1B-Instruct на Triton

Курсовой проект ИТМО. FP16/BF16-веса → симметричная INT4-квантизация → упаковка по два кода в UINT8 → fused W4A16 GEMM → Linear4bit в 112 проекциях Llama. Активации, KV-кеш и общие веса embedding/LM head остаются в 16-битном формате.

Доступны per-channel и группы 32, 64, 128 и 256. По умолчанию для модели используется G64 с масштабами FP32. Для чётной ширины packed-буфер занимает ровно четверть исходного. Масштабы учитываются отдельно.

## Воспроизведение

Нужны Linux x86-64, NVIDIA Ampere или новее, совместимый драйвер, Docker Compose и NVIDIA Container Toolkit. Для сравнения скорости используйте свободную GPU.

```bash
mkdir -p .cache/docker results
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
export EXPERIMENT_GIT_COMMIT="$(git rev-parse HEAD)"
export EXPERIMENT_GIT_DIRTY="$(test -n "$(git status --porcelain)" && echo true || echo false)"
docker compose build
docker compose run --rm experiment python benchmark.py check
docker compose run --rm experiment python -m unittest discover -s tests
docker compose run --rm experiment python benchmark.py all --group-size 64 --compare-scales --output results/reproduction
```

Подкоманды `quant`, `matmul`, `model` и `ppl` запускают отдельные измерения. Для PPL можно передать `--group-sizes channel 64 128`. Для короткой проверки добавьте `--max-windows 2 --decode-tokens 4`. Каждый запуск требует нового каталога `--output`.

`GPU_ID` выбирает GPU, `EXPERIMENT_CACHE` и `RESULTS_DIR` меняют каталоги хоста. Для первого запуска нужен доступ к Hugging Face. Для офлайн-запуска с точными ревизиями в кеше задайте `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`.

## Сравнение ядер v1 и v2 на H100

Ядра v1 ([kernels.py](int4_inference/kernels.py)) включены по умолчанию, v2 ([kernels_v2.py](int4_inference/kernels_v2.py)) выбираются флагом `--kernel v2`. Нужна свободная GPU. Если тесты не прошли, остальные команды не запускайте. Для повтора задайте новые каталоги `--output`. Замеры RTX 4060 лежат в [results/rtx4060](results/rtx4060).

```bash
# 1. Подготовить запуск
mkdir -p .cache/docker results
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
export EXPERIMENT_GIT_COMMIT="$(git rev-parse HEAD)"
export EXPERIMENT_GIT_DIRTY="$(test -n "$(git status --porcelain)" && echo true || echo false)"
docker compose build

# 2. Тесты
docker compose run --rm experiment python -m unittest discover -s tests

# 3. Скорость модели: старое и новое ядро по 3 раза
for i in 1 2 3; do for k in v1 v2; do
docker compose run --rm experiment python benchmark.py model --kernel $k --repeats 7 --group-sizes 64 --output results/h100-v2/model_${k}_$i
done; done

# 4. Умножение матриц: оба ядра сразу
docker compose run --rm experiment python benchmark.py matmul --kernel v2 --output results/h100-v2/matmul

# 5. Качество с новым ядром
docker compose run --rm experiment python benchmark.py ppl --kernel v2 --group-sizes 64 --output results/h100-v2/ppl
```

## Код и результаты

- [int4_inference/](int4_inference) — API, эталон PyTorch, ядра Triton и Linear4bit.
- [benchmark.py](benchmark.py) — единый CLI квантизации, GEMM, prefill, decode и PPL.
- [tests/](tests) — CPU-проверки формата и NLL, CUDA-проверки ядер, слоя и генерации.
- [Отчёт](docs/REPORT.md) · [Итоговые данные](results/final).

## Результаты H100

| Вариант | PPL | Модель, ГБ | Пик оценки, ГБ | Prefill, ток/с | Decode, ток/с |
|---|---:|---:|---:|---:|---:|
| BF16 | 13.157 | 2.472 | 3.229 | 41752 | 86.1 |
| W4 per-channel | 37.895 | 1.014 | 1.769 | 28768 | 58.8 |
| W4 G64 FP32 | 16.136 | 1.073 | 1.829 | 37207 | 91.4 |
| W4 G128 FP32 | 17.014 | 1.042 | 1.798 | 38584 | 86.8 |
| W4 G64 FP16 | 16.127 | 1.042 | 1.798 | 37163 | 98.1 |

Полный WikiText-2 и autoregressive decode на одной разделяемой H100. Скорость в таблице измерена с prompt 512, batch 1. Подробности сравнения GEMM и ограничения в [отчёте](docs/REPORT.md).
