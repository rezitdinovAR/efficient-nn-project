import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton

from int4_inference.evaluate import window_nll
from int4_inference.linear import Linear4bit, replace_llama_linears
from int4_inference.matmul import matmul
from int4_inference.quant import dequantize, grouped_dequantize, quantize


MODEL = "unsloth/Llama-3.2-1B-Instruct"
LLAMA_SHAPES = ((512, 2048), (2048, 2048), (8192, 2048), (2048, 8192))


def time_cuda(fn, repeats, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 1000)
    return median(samples)


def bench_matmul(args, dtype):
    from triton.testing import do_bench

    rows = []
    for n, k in LLAMA_SHAPES:
        original = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
        dense = original.to(dtype)
        packed, scale = quantize(original)
        restored = dequantize(packed, scale)
        for m in (128, 512, 2048):
            x = torch.randn(m, k, device="cuda", dtype=dtype)
            y = matmul(x, packed, scale)
            expected = x.float() @ restored.T
            relative_error = ((y.float() - expected).norm() / expected.norm()).item()
            separate = lambda: torch.nn.functional.linear(x, dequantize(packed, scale).to(dtype))
            separate_error = ((separate().float() - expected).norm() / expected.norm()).item()
            if not relative_error < 0.004:
                raise RuntimeError(f"W4A16 correctness check failed for {(m, n, k)}: {relative_error}")
            if not separate_error < 0.004:
                raise RuntimeError(f"Separate correctness check failed for {(m, n, k)}: {separate_error}")
            torch.nn.functional.linear(x, dense)
            torch.cuda.synchronize()
            w4_ms, w4_p20, w4_p80 = do_bench(lambda: matmul(x, packed, scale), quantiles=(0.5, 0.2, 0.8))
            w16_ms, w16_p20, w16_p80 = do_bench(
                lambda: torch.nn.functional.linear(x, dense), quantiles=(0.5, 0.2, 0.8)
            )
            separate_ms, separate_p20, separate_p80 = do_bench(separate, quantiles=(0.5, 0.2, 0.8))
            row = dict(m=m, n=n, k=k, w4_ms=w4_ms, w16_ms=w16_ms, speedup=w16_ms / w4_ms,
                       separate_pytorch_ms=separate_ms, separate_p20_ms=separate_p20,
                       separate_p80_ms=separate_p80, separate_over_w16=separate_ms / w16_ms,
                       w4_over_w16=w4_ms / w16_ms, separate_over_w4=separate_ms / w4_ms,
                       separate_relative_error=separate_error,
                       w4_p20_ms=w4_p20, w4_p80_ms=w4_p80, w16_p20_ms=w16_p20, w16_p80_ms=w16_p80,
                       packed_bytes=packed.nbytes, scale_bytes=scale.nbytes,
                       w16_bytes=original.nbytes, relative_error=relative_error)
            rows.append(row)
            print(row, flush=True)
    with (args.output / "matmul.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate_variant(model, windows, args):
    sample = windows[0][None].to("cuda")
    forward_ms = time_cuda(lambda: model(input_ids=sample, use_cache=False), args.repeats)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    nll, count = 0.0, 0
    window_losses = []
    forward_total_ms = 0.0
    forward_start = torch.cuda.Event(enable_timing=True)
    forward_end = torch.cuda.Event(enable_timing=True)
    start = perf_counter()
    for index, ids in enumerate(windows):
        ids = ids[None].to("cuda")
        forward_start.record()
        logits = model(input_ids=ids, use_cache=False).logits
        forward_end.record()
        loss, tokens = window_nll(logits, ids)
        loss_value = loss.item()
        nll += loss_value
        window_losses.append(dict(nll=loss_value, scored_tokens=tokens))
        forward_total_ms += forward_start.elapsed_time(forward_end)
        count += tokens
        del logits
        if (index + 1) % 25 == 0:
            print(f"WikiText-2 windows: {index + 1}/{len(windows)}", flush=True)
    peak = torch.cuda.max_memory_allocated()
    evaluation_seconds = perf_counter() - start
    prefill = {}
    for length in (128, 512, 2048):
        if length <= sample.numel():
            prefix = sample[:, :length].contiguous()
            elapsed = time_cuda(lambda: model(input_ids=prefix, use_cache=False), args.repeats)
            prefill[length] = dict(ms=elapsed, tokens_per_second=length * 1000 / elapsed)
    return dict(
        perplexity=math.exp(nll / count), scored_tokens=count, windows=len(windows),
        window_losses=window_losses,
        tokens_per_window=sample.numel(), forward_ms=forward_ms,
        forward_tokens_per_second=sample.numel() * 1000 / forward_ms,
        evaluation_seconds=evaluation_seconds,
        corpus_forward_tokens_per_second=windows.numel() * 1000 / forward_total_ms,
        prefill_by_tokens=prefill,
        evaluation_peak_allocated_bytes=peak,
        parameter_bytes=sum(t.nbytes for t in model.parameters()),
        buffer_bytes=sum(t.nbytes for t in model.buffers()),
    )


def bench_model(args, dtype):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    split = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test",
                         revision=args.dataset_revision)
    ids = tokenizer("\n\n".join(split["text"]), return_tensors="pt").input_ids[0]
    windows = ids[:ids.numel() // args.seq_len * args.seq_len].reshape(-1, args.seq_len)
    if args.max_windows is not None:
        windows = windows[:args.max_windows]
    if not len(windows):
        raise ValueError("No complete WikiText-2 windows")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=args.revision, torch_dtype=dtype,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    ).eval()
    baseline = evaluate_variant(model, windows, args)
    replaced = replace_llama_linears(model)
    if replaced != 112:
        raise RuntimeError(f"Expected 112 transformer projections, replaced {replaced}")
    quantized = evaluate_variant(model, windows, args)
    fused_logits = [model(input_ids=ids[None].to("cuda"), use_cache=False).logits.cpu()
                    for ids in windows[:2]]
    for block in model.model.layers:
        for name, layer in list(block.named_modules()):
            if isinstance(layer, Linear4bit):
                dense = torch.nn.Linear(layer.in_features, layer.out_features,
                                        bias=layer.bias is not None, device=layer.packed.device, dtype=dtype)
                dense.weight.copy_(dequantize(layer.packed, layer.scale, layer.in_features).to(dtype))
                if layer.bias is not None:
                    dense.bias.copy_(layer.bias)
                block.set_submodule(name, dense)
    logit_comparison = []
    for ids, fused in zip(windows[:2], fused_logits):
        logits = model(input_ids=ids[None].to("cuda"), use_cache=False).logits.cpu()
        difference = logits.float() - fused.float()
        logit_comparison.append(dict(max_abs=difference.abs().max().item(),
                                     relative_l2=(difference.norm() / fused.float().norm()).item()))
    del fused_logits
    dequantized = evaluate_variant(model, windows, args)
    results = dict(model=MODEL, model_revision=model.config._commit_hash or args.revision,
                   dataset_revision=args.dataset_revision, dataset_fingerprint=split._fingerprint,
                   replaced_linears=replaced, baseline=baseline, w4=quantized,
                   dequantized_bf16=dequantized, first_windows_logit_comparison=logit_comparison)
    write_json(args.output / "wikitext2.json", results)
    print(results, flush=True)
    if args.groups:
        del model
        torch.cuda.empty_cache()
        grouped_results = {}
        for clipped in (False, True):
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=args.revision, torch_dtype=dtype,
                device_map={"": "cuda:0"}, attn_implementation="sdpa",
            ).eval()
            weight_bytes = 0
            scale_bytes = 0
            replaced = 0
            for block in model.model.layers:
                for layer in block.modules():
                    if isinstance(layer, torch.nn.Linear):
                        n, k = layer.weight.shape
                        weight_bytes += n * ((k + 1) // 2)
                        scale_bytes += n * ((k + 127) // 128) * 4
                        layer.weight.copy_(grouped_dequantize(layer.weight, 128, clip=clipped))
                        replaced += 1
            if replaced != 112:
                raise RuntimeError(f"Expected 112 transformer projections, found {replaced}")
            result = evaluate_variant(model, windows, args)
            result.update(group_size=128, packed_bytes=weight_bytes, scale_bytes=scale_bytes,
                          storage_note="Theoretical packed payload and FP32 scales; BF16 simulation, Triton speed not measured")
            grouped_results["clipped" if clipped else "unclipped"] = result
            write_json(args.output / "grouped.json", grouped_results)
            del model
            torch.cuda.empty_cache()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("matmul", "model", "all"))
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--groups", action="store_true", help="Evaluate group-128 BF16 simulations")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--dataset-revision", default="main")
    args = parser.parse_args()
    if args.seq_len < 2 or args.repeats < 1 or (args.max_windows is not None and args.max_windows < 1):
        parser.error("Use seq_len >= 2, repeats >= 1 and max_windows >= 1")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        parser.error("Select a CUDA runtime in Colab")
    capability = torch.cuda.get_device_capability()
    if args.dtype == "bf16" and capability[0] < 8:
        parser.error("BF16 requires Ampere or newer. Use H100 or pass --dtype fp16 for T4.")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("environment.json", "matmul.csv", "wikitext2.json")):
        parser.error(f"Results already exist in {args.output}. Choose a new --output directory.")
    write_json(args.output / "environment.json", dict(
        gpu=torch.cuda.get_device_name(), capability=capability, cuda=torch.version.cuda,
        torch=torch.__version__, triton=triton.__version__, dtype=args.dtype,
        experiment=args.experiment, repeats=args.repeats, max_windows=args.max_windows,
    ))
    if args.experiment in ("matmul", "all"):
        bench_matmul(args, dtype)
    if args.experiment in ("model", "all"):
        bench_model(args, dtype)


if __name__ == "__main__":
    main()
