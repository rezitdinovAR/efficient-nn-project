# INT4-инференс Llama-3.2-1B на Triton

Авторы: [Трифонов Сергей](https://github.com/Kvazar-Off), [Резитдинов Азат](https://github.com/rezitdinovAR).

Собственные Triton-ядра для квантизации весов Llama-3.2-1B-Instruct в INT4 и инференса квантизованной модели. Схема W4A16: веса хранятся в 4 битах, активации остаются 16-битными (BF16). Ядро квантизации упаковывает веса BF16 в INT4, ядро умножения распаковывает их прямо в регистрах GPU, и квантизованным слоем заменяются все 112 линейных слоёв модели. Эмбеддинги, `lm_head` и KV-кеш остаются в BF16.

## Метод квантизации

Симметричная групповая квантизация (group-wise symmetric), 4 бита, группа по умолчанию 64 веса.

Каждая строка матрицы весов делится на группы по 64 соседних веса. У каждой группы свой масштаб (scale), это множитель, который переводит веса группы в целые коды и обратно:

```math
s = \frac{\max |w|}{7}, \qquad q = \mathrm{round}\left(\frac{w}{s}\right) \in [-7, 7], \qquad \hat w = s \cdot q.
```

Два 4-битных кода упаковываются в один байт `uint8`, масштабы хранятся в FP32, по одному на группу.

Коды занимают ровно в 4 раза меньше BF16. Вместе с масштабами сжатие слоёв при группе 64 равно 3,56×.

## Запуск

Нужны Linux, NVIDIA GPU поколения Ampere или новее, Docker и [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

Образ: [trifonovsa/w4a16-llama-triton:v0.1.0](https://hub.docker.com/r/trifonovsa/w4a16-llama-triton).

```bash
git clone git@github.com:rezitdinovAR/efficient-nn-project.git && cd efficient-nn-project
mkdir -p results .cache/docker
docker compose pull
docker compose run --rm int4 python -m unittest discover -s tests
docker compose run --rm int4 python benchmark.py all --output results/my-run
```

Модель и датасет скачаются в `.cache/docker` при первом запуске. Карта выбирается переменной `GPU_ID` (по умолчанию 0).

Собрать образ из исходников вместо `pull`:

```bash
GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=false docker compose build
```

Опубликовать свою версию: впишите в `.env` имя образа (пример в `.env.example`), затем `docker login`, `docker compose build`, `docker compose push`.

| Команда | Что измеряет |
|---|---|
| `benchmark.py check` | Проверка квантизации и умножения на GPU |
| `benchmark.py quant` | Время квантизации и ошибку восстановленных весов |
| `benchmark.py matmul` | Умножение X16 @ W4ᵀ против X16 @ W16ᵀ на 4 формах весов Llama, M от 1 до 2048 |
| `benchmark.py model` | Скорость модели: prefill и decode, промпт 128, 512 и 2048 токенов, batch 1 |
| `benchmark.py ppl` | Перплексию на WikiText-2 (141 окно по 2048 токенов) |
| `benchmark.py generate` | Ответы BF16 и INT4 на 8 промптов, для ручной оценки (`generation.md`) |
| `benchmark.py all` | Всё сразу |

Основные флаги: `--group-size channel|32|64|128|256` (`channel` означает один масштаб на всю строку) и `--output` (каждый раз новый каталог). Для быстрой проверки добавьте `--max-windows 2 --decode-tokens 4 --repeats 1`:

- `--max-windows 2`: перплексия по 2 окнам WikiText-2 вместо 141;
- `--decode-tokens 4`: при замере скорости модель генерирует 4 токена вместо 128;
- `--repeats 1`: скорость модели меряется один раз вместо 5.

Такой прогон занимает пару минут и проверяет, что всё запускается. Числа из него неточные.

## Результаты

H100, RTX4060, WikiText-2:

| Вариант | Перплексия | Модель, ГБ |
|---|---:|---:|
| BF16 | 13,157 | 2,472 |
| INT4, один масштаб на строку | 37,903 | 1,014 |
| INT4, группы по 64 | 16,136 | 1,073 |
| INT4, группы по 128 | 17,013 | 1,042 |

Скорость, токенов в секунду, группы по 64:

| Карта | Вариант | Prefill, промпт 2048 | Decode, после промпта 512 |
|---|---|---:|---:|
| H100 | BF16 | 91 086 | 129,7 |
| H100 | INT4 | 59 650 | 96,2 |
| RTX 4060 | BF16 | 9 960 | 80,2 |
| RTX 4060 | INT4 | 9 307 | 97,1 |

На RTX 4060 генерация в INT4 быстрее BF16 на 21%: там скорость ограничена чтением весов из памяти. На H100 INT4 медленнее, причина разобрана в отчёте.

Подробности (умножение матриц, память, ошибки, методика, ограничения, идеи по дальнейшнему улучшению) лежат в [отчёте](docs/REPORT.md), исходные данные в [results/](results).

## Как устроено

Triton-ядра находятся в [kernels.py](int4_inference/kernels.py):

- **Квантизация** (`_pack`): одна Triton-программа на группу весов строки. Она находит максимум, считает масштаб, округляет и пишет два кода `q + 8` в один байт.
- **Умножение** (`_gemm`): байты весов распаковываются в регистрах, `tl.dot` умножает BF16-активации на коды с накоплением в FP32, частичная сумма группы умножается на её масштаб. Размер тайла подбирается автоматически один раз на форму матрицы.
- **Один токен** (`_gemv`): при генерации по одному токену работает отдельное ядро умножения матрицы на вектор.
- **Слой** ([linear.py](int4_inference/linear.py)): `Linear4bit` хранит только `uint8`-коды, масштабы и bias. `quantize_model` заменяет q, k, v, o, gate, up и down во всех 16 блоках.

```
int4_inference/   kernels.py (Triton), quant.py, matmul.py, linear.py
benchmarks/       замеры: gemm.py, model.py, ppl.py, generate.py, common.py
benchmark.py      CLI для всех замеров
tests/            проверки формата, ядер, слоя и генерации
results/          h100/{v1,v2,v3,v3-matmul,generate}, rtx4060/{v1,v2}
docs/             отчёт и графики
presentation/     слайды защиты
```
