"""Единая точка входа для всех замеров.

    python benchmark.py check            # быстрая проверка ядра на GPU
    python benchmark.py quant|matmul     # квантизация и GEMM на формах Llama
    python benchmark.py model|ppl        # скорость модели / перплексия WikiText-2
    python benchmark.py all              # всё сразу

Код замеров лежит в benchmarks/. Каждый запуск пишет в новый каталог --output.
"""
import argparse
from pathlib import Path

import torch

from benchmarks.common import DATASET_REVISION, MODEL_REVISION, write_json
from benchmarks.common import environment as make_environment
from benchmarks.gemm import bench_matrices
from benchmarks.model import bench_model
from int4_inference import dequantize, matmul, quantize, quantize_reference
from int4_inference.quant import GROUP_SIZES


def group_arg(value):
    value = None if value == "channel" else int(value)
    if value not in GROUP_SIZES:
        raise argparse.ArgumentTypeError("Use channel, 32, 64, 128 or 256")
    return value


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("check", "quant", "matmul", "model", "ppl", "all"),
                        help="what to measure")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--scale-dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--kernel", choices=("v1", "v2"), default="v1", help="GEMM kernel generation")
    parser.add_argument("--pre-scale", action="store_true", help="scale weights before the dot in the model")
    parser.add_argument("--compare-scales", action="store_true", help="also run the other scale dtype")
    parser.add_argument("--group-size", type=group_arg, default=64, help="weights per scale, or channel")
    parser.add_argument("--group-sizes", type=group_arg, nargs="+", help="quantized model variants for model/ppl")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 16, 32, 64, 128, 512, 2048],
                        help="token counts M for matmul")
    parser.add_argument("--output", type=Path, default=Path("results/run"), help="new directory for results")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-windows", type=int, help="limit WikiText-2 windows (quick run)")
    parser.add_argument("--repeats", type=int, default=5, help="timed generation repeats")
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    args = parser.parse_args()
    if args.seq_len < 2 or args.decode_tokens < 2 or min(args.tokens) < 1 or args.repeats < 1:
        parser.error("Invalid sequence lengths, token counts, or repetitions")
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("max-windows must be positive")
    if args.experiment in ("model", "all") and args.seq_len < 128:
        parser.error("model and all require --seq-len of at least 128")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        parser.error("An NVIDIA CUDA device and CUDA PyTorch are required")
    if torch.cuda.get_device_capability()[0] < 8:
        parser.error("This Triton environment requires NVIDIA Ampere or newer")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    args.group_sizes = list(dict.fromkeys(args.group_sizes or
                            ([None, args.group_size, 64, 128] if args.experiment == "all" else [args.group_size])))
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.experiment == "check":
        test = torch.tensor([[-3, -2, 0, 3, 1]], dtype=dtype, device="cuda")
        scale_dtype = torch.float16 if args.scale_dtype == "fp16" else torch.float32
        packed, scales = quantize(test, args.group_size, scale_dtype=scale_dtype)
        reference = quantize_reference(test, args.group_size, scale_dtype=scale_dtype)
        for actual, expected in zip((packed, scales), reference):
            torch.testing.assert_close(actual, expected)
        dense = dequantize(*reference, test.shape[1], args.group_size)
        if args.pre_scale:
            dense = dense.to(dtype).float()
        expected = (test.float() @ dense.T).to(dtype)
        actual = matmul(test, packed, scales, args.group_size, kernel=args.kernel,
                        pre_scale=args.pre_scale)
        torch.testing.assert_close(actual, expected)
        print(f"Quantization and GEMM {args.kernel} passed on {torch.cuda.get_device_name()}")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    environment = make_environment(args)
    write_json(args.output / "environment.json", environment)
    if args.experiment in ("quant", "matmul", "all"):
        bench_matrices(args, dtype)
    if args.experiment in ("model", "ppl", "all"):
        bench_model(args, dtype, environment)


if __name__ == "__main__":
    main()
