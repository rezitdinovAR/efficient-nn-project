"""Перплексия на WikiText-2: непересекающиеся окна по 2048 токенов, как в GPTQ."""
import math
from pathlib import Path

import torch

from .common import MODEL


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

