"""Render figures from a completed benchmark run."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
env = json.loads((run / "environment.json").read_text())
title = f"{env['gpu_name']} · {env['dtype'].upper()} · {env['gpu_sharing_status']}"


def read_csv(name):
    with (run / name).open(newline="") as file:
        return list(csv.DictReader(file))


rows = read_csv("matmul.csv")
shapes = list(dict.fromkeys((row["n"], row["k"]) for row in rows))
fig, axes = plt.subplots(2, len(shapes), figsize=(14, 6), squeeze=False, layout="constrained")
for i, (n, k) in enumerate(shapes):
    axes[0, i].set_title(f"N={n}, K={k}")
    # "w4" — текущее ядро; остальные имена встречаются в сохранённых прогонах.
    for backend in ("torch_16", "dequant_cached", "w4", "w4_default", "w4_v2"):
        points = [r for r in rows if (r["n"], r["k"], r["backend"]) == (n, k, backend)]
        if not points:
            continue
        for ax, key in zip(axes[:, i], ("latency_ms", "speedup_vs_torch_16")):
            ax.plot([int(p["m"]) for p in points], [float(p[key]) for p in points], ".-", label=backend)
            ax.set_xscale("log", base=2)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Tokens M")
            ax.grid(alpha=.25)
    axes[1, i].axhline(1, color="black", linestyle=":", linewidth=1)
axes[0, 0].set_ylabel("Latency (ms)")
axes[1, 0].set_ylabel("Speedup vs PyTorch (×)")
axes[0, -1].legend(fontsize=8)
fig.suptitle(title)
fig.savefig(out / "gemm.png", dpi=145)
plt.close(fig)

variants = json.loads((run / "wikitext2.json").read_text())["variants"]
infer = read_csv("inference.csv")
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
names = [dict(baseline="BF16", w4_channel="Channel", w4_64="G64", w4_128="G128",
              w4_64_float16="G64 FP16 scales").get(name, name) for name in variants]
axes[0, 0].bar(names, [r["perplexity"] for r in variants.values()])
axes[0, 0].set_ylabel("WikiText-2 perplexity")
for offset, key, label in ((-.2, "model_bytes", "Model tensors"),
                           (.2, "peak_allocated_bytes", "Peak PPL allocation")):
    axes[0, 1].bar([i+offset for i in range(len(names))],
                   [r[key]/1e9 for r in variants.values()], width=.4, label=label)
axes[0, 1].set_xticks(range(len(names)), names)
axes[0, 1].set_ylabel("Memory (GB)")
axes[0, 1].legend()
for ax in axes[0]:
    ax.tick_params(axis="x", rotation=18)
for ax, key, label in zip(axes[1], ("prefill_tokens_per_second", "decode_tokens_per_second"),
                          ("Prefill (tokens/s)", "Decode (tokens/s)")):
    for variant, name in zip(variants, names):
        points = [r for r in infer if r["variant"] == variant]
        ax.plot([int(p["prompt_length"]) for p in points], [float(p[key]) for p in points], "o-", label=name)
    ax.set_xlabel("Prompt tokens (batch = 1)")
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
axes[1, 1].legend(fontsize=8)
fig.suptitle(title)
fig.savefig(out / "model.png", dpi=145)
