# INT4-инференс Llama-3.2-1B на Triton

Собственные Triton-ядра для weight-only квантизации W4A16: веса BF16 → INT4 (по два кода в байте), умножение с распаковкой прямо в ядре, замена 112 линейных слоёв Llama-3.2-1B-Instruct. Активации, KV-кеш, эмбеддинги и `lm_head` остаются 16-битными.

## Запуск

Нужны Linux, NVIDIA GPU Ampere или новее, Docker и [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
git clone git@github.com:rezitdinovAR/efficient-nn-project.git && cd efficient-nn-project
mkdir -p results .cache/docker
docker compose pull
docker compose run --rm int4 python -m unittest discover -s tests
docker compose run --rm int4 python benchmark.py all --kernel v2 --compare-scales --output results/my-run
```

| Команда | Что измеряет |
|---|---|
| `benchmark.py check` | Быстрая проверка ядра на этой GPU |
| `benchmark.py quant` | Квантизация Triton против эталона PyTorch |
| `benchmark.py matmul` | Умножение на 4 формах Llama, M = 1…2048 |
| `benchmark.py model` | Prefill и decode, промпт 128/512/2048, batch 1 |
| `benchmark.py ppl` | Перплексия на WikiText-2 (141 окно по 2048 токенов) |
| `benchmark.py all` | Всё сразу |

Основные флаги: `--kernel v1|v2`, `--group-size channel|32|64|128|256`, `--output` (каждый раз новый каталог). Для быстрой проверки добавьте `--max-windows 2 --decode-tokens 4 --repeats 1`. Модель и датасет скачиваются при первом запуске в `.cache/docker`.

## Результаты

Качество и размер почти не зависят от ядра и карты: PPL у v1, v2, H100 и RTX 4060 расходится не больше чем на 0,01. В таблице — H100, ядро v1:

| Вариант | PPL ↓ | Модель, ГБ |
|---|---:|---:|
| BF16 | 13,157 | 2,472 |
| INT4, шкала на строку | 37,895 | 1,014 |
| INT4, группы по 64 (G64) | 16,136 | 1,073 |
| INT4, группы по 128 | 17,014 | 1,042 |
| INT4 G64, шкалы FP16 | 16,127 | 1,042 |

Скорость, токенов в секунду:

| Карта | Вариант | Prefill, промпт 2048 | Decode, после промпта 512 |
|---|---|---:|---:|
| H100 | BF16 | 91 160 | 135,2 |
| H100 | G64, ядро v1 | 39 303 | 99,9 |
| H100 | G64, ядро v2 | **59 650** | 96,2 |
| RTX 4060 | BF16 | 9 960 | 80,2 |
| RTX 4060 | G64, ядро v1 | 8 465 | 92,5 |
| RTX 4060 | G64, ядро v2 | **9 307** | 97,1 |

- G64 уменьшает модель в 2,3 раза ценой +23% к PPL.
- v2 ускоряет чтение длинного промпта: +52% на H100, +10% на RTX 4060. На коротком промпте (128) на H100 v2 на 6% медленнее v1.
- На H100 сжатая модель медленнее BF16; на RTX 4060 она быстрее в генерации и почти догоняет BF16 в prefill.
- H100 была общей с чужими задачами, отличия до ~10% там не значимы.

Все длины промпта, умножение матриц и методика — в [отчёте](docs/REPORT.md). Исходные данные — в [results/](results).

## Как устроено

- **Квантизация** — [quant_kernel.py](int4_inference/quant_kernel.py): одна Triton-программа на группу весов строки; `scale = max|w| / 7`, `q = round(w / scale) ∈ [-7, 7]`, два кода `q + 8` в одном `uint8`. Эталон на PyTorch — [quant.py](int4_inference/quant.py).
- **Умножение** — [gemm_v1.py](int4_inference/gemm_v1.py), [gemm_v2.py](int4_inference/gemm_v2.py): байты весов распаковываются в регистрах, `tl.dot` в BF16 с накоплением FP32, шкала группы умножает частичную сумму. Для одного токена — отдельный GEMV.
- **v1 и v2** считают одинаково, но v2 сам подбирает размер тайла из 13 вариантов, а v1 всегда берёт один из двух фиксированных.
- **Слой** — [linear.py](int4_inference/linear.py): `Linear4bit` хранит только `uint8`-веса и шкалы; `quantize_model` заменяет q/k/v/o/gate/up/down во всех 16 блоках.

```
int4_inference/   квантизация, ядра v1/v2, Linear4bit
benchmarks/       замеры: gemm.py, model.py, ppl.py, common.py
benchmark.py      CLI для всех замеров
tests/            проверки формата, ядер, слоя и генерации
results/          h100/{v1,v2}, rtx4060/{v1,v2}
docs/             отчёт и графики
presentation/     слайды защиты
```

## Сборка и публикация образа

```bash
export INT4_IMAGE=<логин>/w4a16-llama-triton
docker login
GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=false docker compose build
docker push $INT4_IMAGE:latest
```

После первой публикации замените `dockerhub-user` в [docker-compose.yml](docker-compose.yml) на логин, чтобы `docker compose pull` работал без переменных.
