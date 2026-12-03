import argparse
import csv
import json
import hashlib
import os
import platform
import subprocess
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from int4_inference import Linear4bit, dequantize, matmul, quantize, quantize_model, quantize_reference
from int4_inference.quant import GROUP_SIZES


MODEL = "unsloth/Llama-3.2-1B-Instruct"
MODEL_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
LLAMA_SHAPES = ((512, 2048), (2048, 2048), (8192, 2048), (2048, 8192))


def load_test_windows(args):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    test_file = hf_hub_download(
        "Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset", revision=args.dataset_revision,
    )
    split = load_dataset("parquet", data_files=test_file, split="train")
    dataset_commit = Path(test_file).parents[1].name
    ids = tokenizer("\n\n".join(split["text"]), return_tensors="pt", verbose=False).input_ids[0]
    windows = ids[:ids.numel() // args.seq_len * args.seq_len].reshape(-1, args.seq_len)
    if args.max_windows is not None:
        windows = windows[:args.max_windows]
    if not len(windows):
        raise ValueError("No complete WikiText-2 windows")

    return windows, split._fingerprint, dataset_commit


def load_model(revision, dtype):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, torch_dtype=dtype,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    ).eval()


def window_nll(logits, ids):
    # Limit FP32 scratch space for Llama's large vocabulary.
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    targets = ids[:, 1:]
    for start in range(0, targets.shape[1], 128):
        stop = min(start + 128, targets.shape[1])
        total += torch.nn.functional.cross_entropy(
            logits[:, start:stop].float().transpose(1, 2),
            targets[:, start:stop],
            reduction="sum",
        )
    return total, targets.numel()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def errors(actual, expected):
    difference = actual.float() - expected
    return dict(relative_l2_error=(difference.norm() / expected.norm().clamp_min(1e-30)).item(),
                max_absolute_error=difference.abs().max().item())


def storage(weight, packed, scales):
    total = packed.nbytes + scales.nbytes
    return dict(original_weight_bytes=weight.nbytes, packed_bytes=packed.nbytes,
                scale_bytes=scales.nbytes, quantized_total_bytes=total,
                payload_compression_ratio=weight.nbytes / packed.nbytes,
                effective_compression_ratio=weight.nbytes / total)


def measure(fn):
    from triton.testing import do_bench

    fn()
    torch.cuda.synchronize()
    return do_bench(fn, warmup=15, rep=40, quantiles=(.5, .2, .8))


def bench_matrices(args, dtype):
    from int4_inference.kernels import gemm
    from int4_inference.kernels_v2 import gemm as gemm_v2

    rows, quant_rows = [], []
    scale_dtype = torch.float16 if args.scale_dtype == "fp16" else torch.float32
    for n, k in LLAMA_SHAPES:
        w = torch.randn(n, k, device="cuda", dtype=dtype) * .02
        packed, scales = quantize(w, args.group_size, scale_dtype=scale_dtype)
        restored = dequantize(packed, scales, k, args.group_size)
        size = storage(w, packed, scales)
        for label, sd in (("fp32", torch.float32), ("fp16", torch.float16)):
            p, s = quantize(w, args.group_size, scale_dtype=sd)
            rec = dequantize(p, s, k, args.group_size)
            normalized = w[:1].float()
            gemm_reference = normalized @ rec.T
            gemm_error = errors(matmul(w[:1], p, s, args.group_size), gemm_reference)
            quant_rows.append(dict(n=n, k=k, group_size=args.group_size, scale_dtype=label,
                                   latency_ms=measure(lambda: quantize(w, args.group_size, scale_dtype=sd))[0],
                                   torch_reference_ms=measure(lambda: quantize_reference(
                                       w, args.group_size, scale_dtype=sd))[0],
                                   gemm_relative_l2_error=gemm_error["relative_l2_error"],
                                   **storage(w, p, s), **errors(rec, w.float())))
            del rec, p, s
        if args.experiment == "quant":
            continue
        dense = restored.to(dtype)
        transposed = packed.T.contiguous().T
        xf = w.float()
        for m in args.tokens:
            x = torch.randn(m, k, device="cuda", dtype=dtype)
            original_ref = x.float() @ xf.T
            post_ref = x.float() @ restored.T
            pre_ref = x.float() @ dense.float().T
            baseline = lambda: torch.nn.functional.linear(x, w)
            fused = lambda: matmul(x, packed, scales, args.group_size, tune=True)
            methods = [
                ("torch_16", baseline, original_ref),
                ("triton_16", lambda: gemm(x, w, tune=True), original_ref),
                ("dequant_each", lambda: torch.nn.functional.linear(
                    x, dequantize(packed, scales, k, args.group_size).to(dtype)), pre_ref),
                ("dequant_cached", lambda: torch.nn.functional.linear(x, dense), pre_ref),
                ("w4_default", lambda: matmul(x, packed, scales, args.group_size), post_ref),
                ("w4_tuned", fused, post_ref),
                ("w4_transposed", lambda: matmul(x, transposed, scales, args.group_size, tune=True), post_ref),
            ]
            if args.group_size is not None:
                methods.append(("w4_prescale", lambda: matmul(
                    x, packed, scales, args.group_size, pre_scale=True, tune=True), pre_ref))
            if args.kernel == "v2":
                methods += [("triton_16_v2", lambda: gemm_v2(x, w), original_ref),
                            ("w4_v2", lambda: matmul(x, packed, scales, args.group_size, kernel="v2"), post_ref)]
                if args.group_size is not None:
                    methods.append(("w4_v2_prescale", lambda: matmul(
                        x, packed, scales, args.group_size, pre_scale=True, kernel="v2"), pre_ref))
            baseline_ms = None
            for backend, fn, reference in methods:
                err = errors(fn(), reference)
                if not err["relative_l2_error"] <= .004:
                    raise RuntimeError(f"{backend} {(m, n, k)} exceeds error tolerance: {err}")
                ms, p20, p80 = measure(fn)
                if baseline_ms is None:
                    baseline_ms = ms
                rows.append(dict(backend=backend, dtype=args.dtype, m=m, n=n, k=k,
                                 group_size=args.group_size, scale_dtype=args.scale_dtype,
                                 latency_ms=ms, latency_p20_ms=p20, latency_p80_ms=p80,
                                 speedup_vs_torch_16=baseline_ms / ms, effective_tflops=2*m*n*k/ms/1e9,
                                 **err, **size))
            print(f"GEMM M={m}, N={n}, K={k} complete", flush=True)
    write_csv(args.output / "quant.csv", quant_rows)
    if rows:
        write_csv(args.output / "matmul.csv", rows)


def memory(model):
    tensors = (*model.parameters(), *model.buffers())
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    layers = [layer for layer in model.modules() if isinstance(layer, Linear4bit)]
    original = sum(layer.in_features * layer.out_features * 2 for layer in layers)
    packed = sum(layer.packed.nbytes for layer in layers)
    scales = sum(layer.scales.nbytes for layer in layers)
    return dict(model_bytes=sum(storages.values()), packed_bytes=packed, scale_bytes=scales,
                original_weight_bytes=original, quantized_total_bytes=packed+scales,
                payload_compression_ratio=original / packed if packed else None,
                effective_compression_ratio=original / (packed+scales) if packed else None)


def evaluate(model, windows):
    total, tokens = 0., 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for index, ids in enumerate(windows, 1):
        ids = ids[None].to("cuda")
        logits = model(ids, use_cache=False).logits
        nll, count = window_nll(logits, ids)
        total += nll.item()
        tokens += count
        del logits
        if index % 25 == 0 or index == len(windows):
            print(f"WikiText-2 {index}/{len(windows)}", flush=True)
    return dict(perplexity=math.exp(total / tokens), total_nll=total, scored_tokens=tokens,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def bench_inference(model, sample, args, variant):
    rows = []
    for length in (128, 512, 2048):
        if length > sample.numel():
            continue
        ids = sample[:length].unsqueeze(0).to("cuda")
        # Warm compilation and initialize CUDA before measuring end-to-end latency.
        for steps, repeats in ((2, 1), (args.decode_tokens, args.repeats)):
            times = []
            for _ in range(repeats):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                output = model(ids, use_cache=True)
                token = output.logits[:, -1:].argmax(-1)
                cache = output.past_key_values
                del output
                torch.cuda.synchronize()
                first = perf_counter() - start
                for _ in range(steps - 1):
                    output = model(token, past_key_values=cache, use_cache=True)
                    cache = output.past_key_values
                    token = output.logits[:, -1:].argmax(-1)
                    del output
                torch.cuda.synchronize()
                duration = perf_counter() - start
                cache_bytes = sum(k.nbytes + v.nbytes for k, v in cache)
                times.append((first, duration, duration - first, torch.cuda.max_memory_allocated(),
                              torch.cuda.max_memory_reserved(), cache_bytes))
                del cache
        first, end, decode, peak, reserved, kv = map(median, zip(*times))
        rows.append(dict(variant=variant, prompt_length=length, batch_size=1, generated_tokens=steps,
                         time_to_first_token_ms=first*1000, prefill_tokens_per_second=length/first,
                         time_per_output_token_ms=decode*1000/(steps-1),
                         decode_tokens_per_second=(steps-1)/decode, end_to_end_latency_ms=end*1000,
                         peak_allocated_bytes=int(peak), peak_reserved_bytes=int(reserved), kv_cache_bytes=int(kv)))
    return rows


def bench_model(args, dtype, environment):
    windows, fingerprint, dataset_commit = load_test_windows(args)
    checksum = hashlib.sha256(windows.numpy().tobytes()).hexdigest()
    result = dict(model=MODEL, dataset_revision=dataset_commit, dataset_fingerprint=fingerprint,
                  input_ids_sha256=checksum, sequence_length=args.seq_len, stride=args.seq_len,
                  windows=len(windows), smoke=args.max_windows is not None, variants={})
    choices = [("baseline", None, torch.float32)]
    scale_dtype = torch.float16 if args.scale_dtype == "fp16" else torch.float32
    choices += [(f"w4_{g or 'channel'}", g, scale_dtype) for g in args.group_sizes]
    if args.compare_scales:
        other = torch.float16 if scale_dtype == torch.float32 else torch.float32
        choices.append((f"w4_{args.group_size or 'channel'}_{str(other).split('.')[-1]}", args.group_size, other))
    inference = []
    for name, group, sd in choices:
        print(f"Evaluating {name}", flush=True)
        model = load_model(args.revision, dtype)
        result["model_revision"] = model.config._commit_hash or args.revision
        result["tokenizer_revision"] = result["model_revision"]
        environment.update(model_revision=result["model_revision"], dataset_revision=dataset_commit,
                           input_ids_sha256=checksum)
        write_json(args.output / "environment.json", environment)
        count = 0
        if name != "baseline":
            tied = model.lm_head.weight.data_ptr()
            count = quantize_model(model, group, scale_dtype=sd, kernel=args.kernel, pre_scale=args.pre_scale)
            if count != 112 or len(model.model.layers) != 16:
                raise RuntimeError(f"Unexpected Llama structure: {count} projections")
            if tied != model.lm_head.weight.data_ptr() or tied != model.model.embed_tokens.weight.data_ptr():
                raise RuntimeError("Tied embedding storage changed")
        result["variants"][name] = entry = dict(group_size=group, scale_dtype=str(sd),
                                               replaced_linears=count, **memory(model))
        if args.experiment in ("model", "all"):
            inference.extend(bench_inference(model, windows[0], args, name))
            write_csv(args.output / "inference.csv", inference)
        if args.experiment in ("ppl", "all"):
            entry.update(evaluate(model, windows))
            ref = result["variants"]["baseline"]["perplexity"]
            entry.update(absolute_ppl_delta=entry["perplexity"] - ref,
                         relative_ppl_delta=entry["perplexity"] / ref - 1)
        write_json(args.output / "wikitext2.json", result)
        del model
        torch.cuda.empty_cache()


def group_arg(value):
    value = None if value == "channel" else int(value)
    if value not in GROUP_SIZES:
        raise argparse.ArgumentTypeError("Use channel, 32, 64, 128 or 256")
    return value


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("check", "quant", "matmul", "model", "ppl", "all"))
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--scale-dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--kernel", choices=("v1", "v2"), default="v1")
    parser.add_argument("--pre-scale", action="store_true", help="scale weights before the dot in the model")
    parser.add_argument("--compare-scales", action="store_true")
    parser.add_argument("--group-size", type=group_arg, default=64)
    parser.add_argument("--group-sizes", type=group_arg, nargs="+")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 16, 32, 64, 128, 512, 2048])
    parser.add_argument("--output", type=Path, default=Path("results/run"))
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--repeats", type=int, default=5)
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
    from importlib.metadata import version
    import triton

    args.output.mkdir(parents=True, exist_ok=False)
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
    write_json(args.output / "environment.json", environment)
    if args.experiment in ("quant", "matmul", "all"):
        bench_matrices(args, dtype)
    if args.experiment in ("model", "ppl", "all"):
        bench_model(args, dtype, environment)


if __name__ == "__main__":
    main()
