# Образ для всех замеров: Python 3.12, PyTorch 2.14.1 (CUDA 12.6), Triton 3.8.0.
# Нужен NVIDIA GPU Ampere или новее и NVIDIA Container Toolkit на хосте.
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df

# Triton компилирует вспомогательный C-модуль при первом запуске.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.14.1+cu126 \
      --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

# Модель, датасет и кеш Triton живут в /cache, результаты пишутся в /app/results.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/cache HF_HOME=/cache/huggingface TRITON_CACHE_DIR=/cache/triton
COPY benchmark.py .
COPY benchmarks/ benchmarks/
COPY int4_inference/ int4_inference/
COPY tests/ tests/

# Коммит, из которого собран образ, попадает в environment.json каждого замера.
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
ENV EXPERIMENT_GIT_COMMIT=$GIT_COMMIT EXPERIMENT_GIT_DIRTY=$GIT_DIRTY
LABEL org.opencontainers.image.title="w4a16-llama-triton" \
      org.opencontainers.image.revision=$GIT_COMMIT

RUN install -d -o 1000 -g 1000 /cache /app/results
USER 1000:1000

CMD ["python", "benchmark.py", "check"]
