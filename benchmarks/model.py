"""Замер всей модели: prefill/decode, память и (по желанию) перплексия для каждого варианта."""
import hashlib
from statistics import median
from time import perf_counter

import torch

from int4_inference import Linear4bit, quantize_model

from .common import MODEL, load_model, write_csv, write_json
from .ppl import evaluate, load_test_windows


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

