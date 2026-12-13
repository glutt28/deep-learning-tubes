"""Squeeze-and-Excitation (SE) channel attention modifier for LMFRNet.

Inserts an SEBlock (se_1..se_4) after each transition convolution
(tran_ConvNormRelu1..4) without modifying OurLMFRNet.py.
"""
from torch import nn

try:
    from ..OurLMFRNet import _make_activation
except ImportError:
    from OurLMFRNet import _make_activation


class SEBlock(nn.Module):
    """Channel-wise Squeeze-and-Excitation block."""

    def __init__(self, channels, reduction=16, act='relu'):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            _make_activation(act),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x.mean(dim=(2, 3)))
        return x * w[:, :, None, None]


def apply_se(model, reduction=16, act='relu'):
    """Insert an SEBlock after each transition layer (4 points) in model.features."""
    layers = nn.Sequential()
    for name, module in model.features.named_children():
        layers.add_module(name, module)
        if name.startswith('tran_ConvNormRelu'):
            layers.add_module(
                'se_' + name[-1],
                SEBlock(module.conv.out_channels, reduction=reduction, act=act),
            )
    model.features = layers
    return model
