import torch
from torch import nn

from .matmul import matmul
from .quant import quantize


class Linear4bit(nn.Module):
    def __init__(self, in_features, packed, scale, bias=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = packed.shape[0]
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.inference_mode()
    def from_linear(cls, linear):
        packed, scale = quantize(linear.weight)
        bias = None if linear.bias is None else linear.bias.detach().clone()
        return cls(linear.in_features, packed, scale, bias)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        y = matmul(x.reshape(-1, self.in_features), self.packed, self.scale)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*x.shape[:-1], self.out_features)


def replace_llama_linears(model):
    replaced = 0
    for block in model.model.layers:
        for name, layer in list(block.named_modules()):
            if isinstance(layer, nn.Linear):
                block.set_submodule(name, Linear4bit.from_linear(layer))
                replaced += 1
    return replaced
