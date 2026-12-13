"""Modular experiment registry and model modifiers for LMFRNet.

Keeps OurLMFRNet.py close to the original paper baseline while allowing new
architectural modifiers and declarative experiment templates to live here.
"""
try:
    from ..OurLMFRNet import LMFRNet
    from .depthwise import DepthwiseSeparableConv, apply_depthwise
    from .se import SEBlock, apply_se
    from .presets import BASELINE_DEFAULTS, EXPERIMENTS, format_experiments_table
except ImportError:
    from OurLMFRNet import LMFRNet
    from experiments.depthwise import DepthwiseSeparableConv, apply_depthwise
    from experiments.se import SEBlock, apply_se
    from experiments.presets import BASELINE_DEFAULTS, EXPERIMENTS, format_experiments_table

CONV_TYPES = ('standard', 'depthwise')


def normalize_growth_rate(growth_rate):
    """Normalize growth_rate to a 4-stage list of ints divisible by 4."""
    if growth_rate is None:
        return [24, 24, 24, 24]
    if isinstance(growth_rate, int):
        gr = [growth_rate] * 4
    else:
        gr = [int(g) for g in growth_rate]
        if len(gr) == 1:
            gr = gr * 4
        elif len(gr) != 4:
            raise ValueError(
                f"growth_rate must have 1 or 4 integers, got {len(gr)}: {gr}"
            )
    if any(g <= 0 or g % 4 != 0 for g in gr):
        raise ValueError(
            f"Each growth_rate value must be a positive multiple of 4, got {gr}"
        )
    return gr


def apply_experiment_preset(args):
    """Fill unset CLI arguments from --experiment preset, then baseline defaults.

    Any flag explicitly provided on the command line overrides the preset.
    """
    preset = {}
    if getattr(args, 'experiment', None):
        if args.experiment not in EXPERIMENTS:
            valid = ', '.join(EXPERIMENTS.keys())
            raise ValueError(f"Unknown experiment '{args.experiment}'. Available: {valid}")
        preset = EXPERIMENTS[args.experiment]

    for key, fallback in BASELINE_DEFAULTS.items():
        if getattr(args, key, None) is None:
            val = preset.get(key, fallback)
            setattr(args, key, list(val) if isinstance(val, list) else val)

    args.growth_rate = normalize_growth_rate(args.growth_rate)

    if getattr(args, 'checkpoint_dir', None) is None:
        if getattr(args, 'experiment', None):
            args.checkpoint_dir = f'./checkpoint-{args.experiment}'
        else:
            args.checkpoint_dir = './checkpoint'

    return args


def build_model(num_classes=10, act='relu', conv='standard', se=False, se_reduction=16, growth_rate=None):
    """Build baseline LMFRNet and apply optional architectural modifiers."""
    gr = normalize_growth_rate(growth_rate)
    model = LMFRNet(growth_rate=gr, num_classes=num_classes, act=act)
    if conv == 'depthwise':
        model = apply_depthwise(model, act=act)
    elif conv != 'standard':
        raise ValueError(f"Unsupported conv type '{conv}'. Choose from: {', '.join(CONV_TYPES)}")
    if se:
        model = apply_se(model, reduction=se_reduction, act=act)
    return model


__all__ = [
    'BASELINE_DEFAULTS',
    'CONV_TYPES',
    'DepthwiseSeparableConv',
    'EXPERIMENTS',
    'SEBlock',
    'apply_depthwise',
    'apply_experiment_preset',
    'apply_se',
    'build_model',
    'format_experiments_table',
    'normalize_growth_rate',
]
