FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir torch==2.14.1+cu126 \
      --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir -r requirements-docker.txt \
    && python -m pip check

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/cache HF_HOME=/cache/huggingface TRITON_CACHE_DIR=/cache/triton
COPY benchmark.py .
COPY int4_inference/ int4_inference/
COPY tests/ tests/

RUN install -d -o 1000 -g 1000 /cache /app/results
USER 1000:1000

CMD ["python", "benchmark.py", "check"]
