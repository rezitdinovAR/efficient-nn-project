"""Feasibility check: Triton on this machine + minimal prototypes of both kernels.

Not the final implementation -- a smoke test proving that the building blocks
(bf16 tl.dot, uint8 nibble unpack, pack via shifts) compile and are correct here.

Run:  .venv\\Scripts\\python.exe scripts\\check_env.py
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


# --------------------------------------------------------------------------
# Kernel 1 (prototype): fp16 -> int4 (symmetric, per-row scale) -> 2 nibbles/uint8
# --------------------------------------------------------------------------
@triton.jit
def quant_pack_kernel(w_ptr, q_ptr, scale_ptr, K, stride_wn, stride_qn, BLOCK_K: tl.constexpr):
    n = tl.program_id(0)
    w_row = w_ptr + n * stride_wn
    q_row = q_ptr + n * stride_qn

    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_row + offs, mask=offs < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(w))
    scale = tl.max(amax, axis=0) / 7.0
    scale = tl.where(scale > 0, scale, 1.0)
    tl.store(scale_ptr + n, scale)

    for k0 in range(0, K, BLOCK_K):
        offs_p = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        offs = offs_p[:, None] * 2 + tl.arange(0, 2)[None, :]
        w = tl.load(w_row + offs, mask=offs < K, other=0.0).to(tl.float32)
        q = tl.floor(w / scale + 0.5)
        q = tl.minimum(tl.maximum(q, -8.0), 7.0) + 8.0
        shift = tl.arange(0, 2)[None, :] * 4
        packed = tl.sum(q.to(tl.int32) << shift, axis=1)
        tl.store(q_row + offs_p, packed.to(tl.uint8), mask=offs_p < K // 2)


def quant_pack(w):
    N, K = w.shape
    q = torch.empty((N, K // 2), dtype=torch.uint8, device=w.device)
    scale = torch.empty((N,), dtype=torch.float32, device=w.device)
    quant_pack_kernel[(N,)](w, q, scale, K, w.stride(0), q.stride(0), BLOCK_K=1024)
    return q, scale


def quant_pack_ref(w):
    w = w.float()
    scale = w.abs().amax(dim=1) / 7.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (torch.floor(w / scale[:, None] + 0.5).clamp(-8, 7) + 8).to(torch.uint8)
    return q[:, 0::2] | (q[:, 1::2] << 4), scale


def dequant_ref(packed, scale):
    q = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(1)
    return (q.float() - 8) * scale[:, None]


# --------------------------------------------------------------------------
# Kernel 2 (prototype): Y = X(bf16) @ dequant(W4)^T, scale applied after the K loop
# --------------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=4, num_stages=2),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_w4_kernel(
    x_ptr, q_ptr, scale_ptr, y_ptr, M, N, K,
    stride_xm, stride_xk, stride_qn, stride_qk, stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, BLOCK_K // 2)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    q_ptrs = q_ptr + offs_n[:, None] * stride_qn + offs_kp[None, :] * stride_qk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        p = tl.load(q_ptrs, mask=offs_kp[None, :] < K // 2 - k * (BLOCK_K // 2), other=0)
        w = tl.interleave(p & 0xF, p >> 4)                 # (BLOCK_N, BLOCK_K), values 0..15
        w = (w.to(tl.int16) - 8).to(x_ptr.dtype.element_ty)  # exact in bf16/fp16
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K * stride_xk
        q_ptrs += (BLOCK_K // 2) * stride_qk

    scale = tl.load(scale_ptr + offs_n)
    y = (acc * scale[None, :]).to(y_ptr.dtype.element_ty)

    offs_ym = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_yn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    y_ptrs = y_ptr + offs_ym[:, None] * stride_ym + offs_yn[None, :] * stride_yn
    tl.store(y_ptrs, y, mask=(offs_ym[:, None] < M) & (offs_yn[None, :] < N))


def matmul_w4(x, packed, scale):
    M, K = x.shape
    N = packed.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    matmul_w4_kernel[grid](
        x, packed, scale, y, M, N, K,
        x.stride(0), x.stride(1), packed.stride(0), packed.stride(1), y.stride(0), y.stride(1),
    )
    return y


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | cuda {torch.version.cuda}")
    print(f"gpu: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
    torch.manual_seed(0)
    dev = "cuda"

    # -- kernel 1 -----------------------------------------------------------
    N, K = 2048, 2048
    w16 = (torch.randn(N, K, device=dev) * 0.02).half()
    packed, scale = quant_pack(w16)
    packed_ref, scale_ref = quant_pack_ref(w16)
    print("\n[quant+pack] packed equal to torch reference:", torch.equal(packed, packed_ref),
          "| scale max abs diff:", (scale - scale_ref).abs().max().item())
    print(f"[quant+pack] fp16 bytes {w16.nbytes} -> packed bytes {packed.nbytes} "
          f"(x{w16.nbytes / packed.nbytes:.2f}; +{scale.nbytes} bytes of scales)")

    # -- kernel 2 -----------------------------------------------------------
    w_deq = dequant_ref(packed, scale).to(torch.bfloat16)
    for M in (128, 512, 2048):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        y = matmul_w4(x, packed, scale)
        y_ref = (x.float() @ dequant_ref(packed, scale).T)
        rel = ((y.float() - y_ref).norm() / y_ref.norm()).item()
        t_w4 = do_bench(lambda: matmul_w4(x, packed, scale), warmup=50, rep=200)
        t_w16 = do_bench(lambda: torch.nn.functional.linear(x, w_deq), warmup=50, rep=200)
        print(f"[matmul] M={M:5d} N={N} K={K} | rel.err vs fp32 ref {rel:.2e} | "
              f"W4 triton {t_w4:.3f} ms | W16 torch bf16 {t_w16:.3f} ms | ratio {t_w4 / t_w16:.2f}x")
    print("\nbest autotune config:", matmul_w4_kernel.best_config)


if __name__ == "__main__":
    main()
