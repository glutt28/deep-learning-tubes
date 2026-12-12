"""LMFRNet experiment: replace only the three 3x3 convolutions in each MF block.
Based on Wan & Yao (2024), DOI: 10.3390/electronics13010129.
Original implementation: https://github.com/wgqhandsome/LMFRNet
"""
import math
import torch
from torch import nn

try:
    from .OurLMFRNet import LMFRNet, MMConv
except ImportError:
    from OurLMFRNet import LMFRNet, MMConv


class DepthwiseSeparableConv(nn.Module):
    """Linear depthwise 3x3 + pointwise 1x1, then BN and ReLU as in original."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # Fan-out per group (depthwise) and original fan-out rule (pointwise).
        nn.init.normal_(self.depthwise.weight, 0, math.sqrt(2 / 9))
        nn.init.normal_(self.pointwise.weight, 0, math.sqrt(2 / out_channels))
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, x):
        return self.relu(self.norm(self.pointwise(self.depthwise(x))))


class LMFRNetDepthwise(LMFRNet):
    def __init__(self, num_classes=100):
        super().__init__(num_classes=num_classes)
        for block in list(self.modules()):
            if isinstance(block, MMConv):
                for name in ('branch33a', 'branch33b', 'branch33c'):
                    old = getattr(block, name).conv
                    setattr(block, name, DepthwiseSeparableConv(old.in_channels, old.out_channels))


def model_stats(model):
    """Count parameters and Conv2d/Linear MACs per 32x32 RGB image.
    Excludes BN, ReLU, pooling, concatenation, biases and data movement.
    """
    macs = 0
    handles = []
    def count(layer, inputs, output):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):
            kh, kw = layer.kernel_size
            macs += output.numel() * (layer.in_channels // layer.groups) * kh * kw
        else:
            macs += output.numel() * layer.in_features
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            handles.append(layer.register_forward_hook(count))
    was_training = model.training
    model.eval()
    try:
        param = next(model.parameters())
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 32, 32, device=param.device, dtype=param.dtype))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return {'parameters': sum(p.numel() for p in model.parameters()),
            'macs_conv_linear': macs, 'output_shape': list(out.shape)}


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name, model in [('Original', LMFRNet(num_classes=100)), ('Depthwise', LMFRNetDepthwise(num_classes=100))]:
        print(name, model_stats(model))
