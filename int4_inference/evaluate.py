import torch
from torch.nn import functional as F


def window_nll(logits, ids):
    # Limit FP32 scratch space for Llama's large vocabulary.
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    targets = ids[:, 1:]
    for start in range(0, targets.shape[1], 128):
        stop = min(start + 128, targets.shape[1])
        total += F.cross_entropy(
            logits[:, start:stop].float().transpose(1, 2),
            targets[:, start:stop],
            reduction="sum",
        )
    return total, targets.numel()
