"""Замер квантизации и умножения матриц на формах Llama (синтетические веса)."""
import torch

from int4_inference import dequantize, matmul, quantize, quantize_reference

from .common import LLAMA_SHAPES, measure, write_csv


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


def bench_matrices(args, dtype):
    from int4_inference.gemm_v1 import gemm
    from int4_inference.gemm_v2 import gemm as gemm_v2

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

