import torch
from torch import nn

from .matmul import matmul
from .quant import check_packed, quantize


class Linear4bit(nn.Module):
    """Замена nn.Linear: хранит uint8-веса, FP32-шкалы и bias; считает через matmul."""

    def __init__(self, in_features, packed, scales, bias=None, group_size=None):
        super().__init__()
        check_packed(packed, scales, in_features, group_size)
        self.in_features = in_features
        self.out_features = packed.shape[0]
        self.group_size = group_size
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.inference_mode()
    def from_linear(cls, linear, group_size=64):
        packed, scales = quantize(linear.weight, group_size)
        bias = None if linear.bias is None else linear.bias.detach().clone()
        return cls(linear.in_features, packed, scales, bias, group_size)

    def forward(self, x):
        if not x.ndim or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        y = matmul(x.reshape(-1, self.in_features), self.packed, self.scales, self.group_size)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*x.shape[:-1], self.out_features)


def quantize_model(model, group_size=64):
    """Заменить все nn.Linear внутри блоков Llama (q/k/v/o/gate/up/down). lm_head общий
    с эмбеддингами и остаётся 16-битным. Возвращает число заменённых слоёв."""
    replaced = 0
    for block in model.model.layers:
        for name, layer in list(block.named_modules()):
            if isinstance(layer, nn.Linear):
                block.set_submodule(name, Linear4bit.from_linear(layer, group_size))
                replaced += 1
    return replaced
