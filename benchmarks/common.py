"""Общее для всех замеров: модель, файлы результатов, окружение запуска."""
import csv
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import torch

MODEL = "unsloth/Llama-3.2-1B-Instruct"
MODEL_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
# Формы проекций Llama-3.2-1B, N x K: k/v, q/o, gate/up, down.
LLAMA_SHAPES = ((512, 2048), (2048, 2048), (8192, 2048), (2048, 8192))


def load_model(revision, dtype):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, torch_dtype=dtype,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    ).eval()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measure(fn):
    from triton.testing import do_bench

    fn()
    torch.cuda.synchronize()
    return do_bench(fn, warmup=15, rep=40, quantiles=(.5, .2, .8))


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(args):
    """Версии, GPU, коммит и аргументы запуска — сохраняются рядом с результатами."""
    import triton
    from importlib.metadata import version

    git_dirty_env = os.getenv("EXPERIMENT_GIT_DIRTY")
    if git_dirty_env in ("true", "false"):
        git_dirty = git_dirty_env == "true"
    else:
        git_status = command("git", "status", "--porcelain")
        git_dirty = None if git_status is None else bool(git_status)
    free, total = torch.cuda.mem_get_info()
    environment = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                       git_commit=os.getenv("EXPERIMENT_GIT_COMMIT") or command("git", "rev-parse", "HEAD"),
                       git_dirty=git_dirty,
                       gpu_name=torch.cuda.get_device_name(), gpu_compute_capability=torch.cuda.get_device_capability(),
                       gpu_total_memory=total, gpu_free_memory_at_start=free,
                       nvidia_driver_version=command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
                       gpu_sharing_status="other allocations present" if total-free > 1024**3 else "no large allocations at start",
                       cuda_version=torch.version.cuda, python_version=platform.python_version(),
                       torch_version=torch.__version__, triton_version=triton.__version__,
                       transformers_version=version("transformers"), datasets_version=version("datasets"),
                       model_id=MODEL, model_revision=args.revision, dataset_revision=args.dataset_revision,
                       input_ids_sha256=None, seed=0, dtype=args.dtype, group_size=args.group_size,
                       scale_dtype=args.scale_dtype, attention_backend="sdpa",
                       benchmark_arguments={**vars(args), "output": str(args.output)})
    return environment
