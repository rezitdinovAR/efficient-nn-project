"""Замер квантизации и умножения X16 @ W4^T против X16 @ W16^T на формах Llama (синтетические веса)."""
import torch

from int4_inference import dequantize, matmul, quantize, quantize_reference

from .common import LLAMA_SHAPES, measure, write_csv


def errors(actual, expected, prefix=""):
    """Относительная L2-ошибка ||Y - Y_ref|| / ||Y_ref|| и максимум модуля ошибки (для отладки)."""
    difference = actual.float() - expected
    return {f"{prefix}relative_l2_error": (difference.norm() / expected.norm().clamp_min(1e-30)).item(),
            f"{prefix}max_absolute_error": difference.abs().max().item()}


def storage(weight, packed, scales):
    total = packed.nbytes + scales.nbytes
    return dict(original_weight_bytes=weight.nbytes, packed_bytes=packed.nbytes,
                scale_bytes=scales.nbytes, quantized_total_bytes=total,
                payload_compression_ratio=weight.nbytes / packed.nbytes,
                effective_compression_ratio=weight.nbytes / total)


def bench_matrices(args, dtype):
    rows, quant_rows = [], []
    g = args.group_size
    for n, k in LLAMA_SHAPES:
        w = torch.randn(n, k, device="cuda", dtype=dtype) * .02
        packed, scales = quantize(w, g)
        restored = dequantize(packed, scales, k, g)
        size = storage(w, packed, scales)
        quant_rows.append(dict(n=n, k=k, group_size=g,
                               latency_ms=measure(lambda: quantize(w, g))[0],
                               torch_reference_ms=measure(lambda: quantize_reference(w, g))[0],
                               **size, **errors(restored, w.float())))
        if args.experiment == "quant":
            continue
        dense = restored.to(dtype)
        for m in args.tokens:
            x = torch.randn(m, k, device="cuda", dtype=dtype)
            original = x.float() @ w.float().T
            methods = [
                # X16 @ W16^T (cuBLAS) — эталон скорости.
                ("torch_16", lambda: torch.nn.functional.linear(x, w), original),
                # Деквантизованные веса держатся в памяти: та же точность, без экономии памяти.
                ("dequant_cached", lambda: torch.nn.functional.linear(x, dense), x.float() @ dense.float().T),
                # X16 @ W4^T нашим ядром.
                ("w4", lambda: matmul(x, packed, scales, g), x.float() @ restored.T),
            ]
            baseline_ms = None
            for backend, fn, reference in methods:
                y = fn()
                # Ошибка арифметики (к своему эталону) и полная ошибка к X @ W исходных BF16-весов.
                err = {**errors(y, reference), **errors(y, original, "vs_bf16_weights_")}
                if not err["relative_l2_error"] <= .004:
                    raise RuntimeError(f"{backend} {(m, n, k)} exceeds error tolerance: {err}")
                ms, p20, p80 = measure(fn)
                baseline_ms = baseline_ms or ms
                rows.append(dict(backend=backend, dtype=args.dtype, m=m, n=n, k=k, group_size=g,
                                 latency_ms=ms, latency_p20_ms=p20, latency_p80_ms=p80,
                                 speedup_vs_torch_16=baseline_ms / ms, effective_tflops=2*m*n*k/ms/1e9,
                                 **err, **size))
            print(f"GEMM M={m}, N={n}, K={k} complete", flush=True)
    write_csv(args.output / "quant.csv", quant_rows)
    if rows:
        write_csv(args.output / "matmul.csv", rows)
