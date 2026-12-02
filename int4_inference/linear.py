import torch
from torch import nn

from .matmul import matmul
from .quant import check_packed, quantize


class Linear4bit(nn.Module):
    def __init__(self, in_features, packed, scales, bias=None, group_size=None, kernel="v1", pre_scale=False):
        super().__init__()
        check_packed(packed, scales, in_features, group_size)
        self.in_features = in_features
        self.out_features = packed.shape[0]
        self.group_size = group_size
        self.kernel = kernel
        self.pre_scale = pre_scale and group_size is not None
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.inference_mode()
    def from_linear(cls, linear, group_size=64, *, scale_dtype=torch.float32, kernel="v1", pre_scale=False):
        packed, scales = quantize(linear.weight, group_size, scale_dtype=scale_dtype)
        bias = None if linear.bias is None else linear.bias.detach().clone()
        return cls(linear.in_features, packed, scales, bias, group_size, kernel, pre_scale)

    def get_extra_state(self):
        return {"in_features": self.in_features, "group_size": self.group_size}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Instantiate Linear4bit with the saved input width and group size")

    def forward(self, x):
        if not x.ndim or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        y = matmul(x.reshape(-1, self.in_features), self.packed, self.scales, self.group_size,
                   pre_scale=self.pre_scale, kernel=self.kernel)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*x.shape[:-1], self.out_features)


def quantize_model(model, group_size=64, *, scale_dtype=torch.float32, kernel="v1", pre_scale=False):
    """Replace dense projections within Llama Transformer blocks in place."""
    replaced = 0
    for block in model.model.layers:
        for name, layer in list(block.named_modules()):
            if isinstance(layer, nn.Linear):
                block.set_submodule(name, Linear4bit.from_linear(
                    layer, group_size, scale_dtype=scale_dtype, kernel=kernel, pre_scale=pre_scale))
                replaced += 1
    return replaced
