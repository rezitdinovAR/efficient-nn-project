# Triton INT4 inference for Llama-3.2-1B-Instruct

[Русский](README.md) · **English**

An ITMO course project on weight quantization and inference for [Llama-3.2-1B-Instruct](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct). **W4A16** stores linear weights in INT4 and keeps activations in BF16. On an H100, this reduced model parameter and buffer storage by **59%**. Forward throughput on WikiText-2 fell by nearly a factor of three, and perplexity rose from **13.16 to 37.34**.

## Assignment and implementation

| Assignment requirement | Implementation |
|---|---|
| 1. Quantize a 2D FP16 matrix to INT4 and pack the weights into 8- or 32-bit containers | Symmetric quantization uses one FP32 scale per row. Each `uint8` stores two INT4 weights. For an even matrix width, the packed weight buffer is exactly one quarter of the FP16 size. [Quantization code](int4_inference/quant.py) |
| 2. Multiply BF16 activations by INT4 weights, `X @ W.T` | The Triton kernel unpacks weights during matrix multiplication, accumulates in FP32, and applies the scale after accumulation. [Triton kernels](int4_inference/kernels.py) |
| 3. Compare W4A16 and BF16 on Llama weight shapes at 128, 512, and 2048 tokens | The benchmark covers all 12 combinations of four projection weight shapes and three input lengths. The dense baseline uses `torch.nn.functional.linear`. [Matrix multiplication data](results/h100-bf16/matmul.csv) |
| 4. Integrate a quantized linear layer into Llama | `Linear4bit` replaces 112 attention and MLP projections. The shared embedding and `lm_head` weights stay in BF16. [Model integration](int4_inference/linear.py) |
| 5. Measure speed and perplexity on WikiText-2 | Both variants use the same 141 windows of 2,048 tokens, with 288,627 next-token predictions scored. [Model results](results/h100-bf16/wikitext2.json) |

The implementation uses Triton. Separate CUDA kernels were optional in the assignment.

## H100 results

| Model metric | BF16 | W4A16 |
|---|---:|---:|
| Parameters and buffers, GB | 2.47 | 1.01 |
| Peak allocated memory during evaluation, GB | 3.23 | 1.77 |
| WikiText-2 forward throughput, thousand tokens/s | 105.2 | 35.5 |
| WikiText-2 perplexity | 13.16 | 37.34 |

Including scales, the quantized matrices were **3.984–3.996 times smaller**. W4A16 had higher latency in all 12 matrix multiplication cases. The W4A16-to-BF16 latency ratio ranged from **3.22 to 11.15**. The table reports forward throughput on existing text. Total evaluation time, including loss computation, is in the [report](docs/REPORT.md).

## Reproduce the experiment

Run from the repository root on Linux with an NVIDIA H100, a CUDA build of PyTorch, and a compatible Triton version.

```bash
python -m pip install -r requirements-colab.txt
python -m scripts.check_env
python -m unittest discover -s tests -v
python benchmark.py all --output results/h100-reproduction
```

Use a fresh `--output` directory for each run. The [run guide](docs/RUN.md) covers H100, Colab, and the separate FP16 experiment on T4. [Colab notebook](notebooks/Colab.ipynb)

Add `--groups` to evaluate groupwise INT4 weights through BF16 layers; start with `model --max-windows 2` before a full run. Preliminary results and the limitations of measurements on a shared H100 are documented in the [report](docs/REPORT.md).

## Repository materials

- [Report and methodology](docs/REPORT.md) · [Raw H100 results](results/h100-bf16) · [Smoke run](results/smoke)
- [Defense outline](presentation/README.md)
- [Initial research plan](docs/PLAN.md) · [Reading list](docs/materials.md)

The supporting Markdown documents are in Russian. The inference package is in [int4_inference/](int4_inference), the benchmark entry point is [benchmark.py](benchmark.py), and GPU checks and tests are in [scripts/](scripts) and [tests/](tests).
