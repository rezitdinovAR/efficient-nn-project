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
docker compose run --rm experiment python benchmark.py check --kernel v2
docker compose run --rm experiment python -m unittest discover -s tests
```

После успешных тестов запустите полный эксперимент с v1.

```bash
docker compose run --rm experiment python benchmark.py all --group-size 64 --compare-scales --output results/reproduction
```

`quant` сравнивает упаковку Triton и PyTorch, `matmul` измеряет умножение матриц, `model` — генерацию, `ppl` — качество на WikiText-2. Для короткого прогона `all` добавьте `--tokens 1 128 --max-windows 2 --decode-tokens 4 --repeats 1`. Для каждого прогона укажите новый каталог `--output`.

`GPU_ID` выбирает GPU, `EXPERIMENT_CACHE` и `RESULTS_DIR` меняют каталоги хоста. Для первого запуска нужен доступ к Hugging Face. Для офлайн-запуска с точными ревизиями в кеше задайте `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`.

## Сравнение ядер v1 и v2 на H100

После сборки и тестов выполните на свободной H100 команды ниже. `model` и `ppl` используют ядро из `--kernel`. `matmul --kernel v2` пишет замеры обоих ядер в один CSV. Замеры RTX 4060 доступны в [results/rtx4060](results/rtx4060).

```bash
for i in 1 2 3; do
  for kernel in v1 v2; do
    docker compose run --rm experiment python benchmark.py model \
      --kernel "$kernel" --repeats 7 --group-size 64 \
      --output "results/h100-comparison/model_${kernel}_$i"
  done
done

docker compose run --rm experiment python benchmark.py matmul \
  --kernel v2 --output results/h100-comparison/matmul
docker compose run --rm experiment python benchmark.py ppl \
  --kernel v2 --group-size 64 --output results/h100-comparison/ppl
```

## Код и результаты

- [int4_inference/](int4_inference) — API, эталон PyTorch, ядра Triton и Linear4bit.
- [benchmark.py](benchmark.py) — единый CLI квантизации, GEMM, prefill, decode и PPL.
- [tests/](tests) — CPU-проверки формата и NLL, CUDA-проверки ядер, слоя и генерации.
- [Отчёт](docs/REPORT.md) · [Итоговые данные](results/final).

## Результаты v1 на H100

| Вариант | PPL | Модель, ГБ | Пик оценки, ГБ | Prefill, ток/с | Decode, ток/с |
|---|---:|---:|---:|---:|---:|
| BF16 | 13.157 | 2.472 | 3.229 | 41752 | 86.1 |
| W4 per-channel | 37.895 | 1.014 | 1.769 | 28768 | 58.8 |
| W4 G64 FP32 | 16.136 | 1.073 | 1.829 | 37207 | 91.4 |
| W4 G128 FP32 | 17.014 | 1.042 | 1.798 | 38584 | 86.8 |
| W4 G64 FP16 | 16.127 | 1.042 | 1.798 | 37163 | 98.1 |

Таблица взята из сохранённого прогона [results/final](results/final). Качество измерено на полном WikiText-2. Скорость измерена на разделяемой H100 с prompt 512, batch 1. Методика и результаты GEMM описаны в [отчёте](docs/REPORT.md).
