"""Depthwise separable convolution modifier for LMFRNet.

Replaces the three 3x3 convolutions (branch33a, branch33b, branch33c) in each
MMConv block with a linear 3x3 depthwise + 1x1 pointwise + BN + activation
block while keeping OurLMFRNet.py untouched.
"""
import math
from torch import nn

try:
    from ..OurLMFRNet import MMConv, _make_activation
except ImportError:
    from OurLMFRNet import MMConv, _make_activation


class DepthwiseSeparableConv(nn.Module):
    """Linear depthwise 3x3 + pointwise 1x1, then BN and activation."""

    def __init__(self, in_channels, out_channels, act='relu'):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1,
            groups=in_channels, bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = _make_activation(act)

        # Fan-out per group (depthwise) and original fan-out rule (pointwise).
        nn.init.normal_(self.depthwise.weight, 0, math.sqrt(2 / 9))
        nn.init.normal_(self.pointwise.weight, 0, math.sqrt(2 / out_channels))
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, x):
        return self.act(self.norm(self.pointwise(self.depthwise(x))))


def apply_depthwise(model, act='relu'):
    """Patch MMConv 3x3 branches in-place to use DepthwiseSeparableConv."""
    for module in list(model.modules()):
        if isinstance(module, MMConv):
            for branch_name in ('branch33a', 'branch33b', 'branch33c'):
                old_conv = getattr(module, branch_name).conv
                setattr(
                    module,
                    branch_name,
                    DepthwiseSeparableConv(
                        old_conv.in_channels, old_conv.out_channels, act=act
                    ),
                )
    return model
