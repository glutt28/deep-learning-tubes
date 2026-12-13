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
            setattr(args, key, preset.get(key, fallback))

    if getattr(args, 'checkpoint_dir', None) is None:
        if getattr(args, 'experiment', None):
            args.checkpoint_dir = f'./checkpoint-{args.experiment}'
        else:
            args.checkpoint_dir = './checkpoint'

    return args


def build_model(num_classes=10, act='relu', conv='standard', se=False, se_reduction=16):
    """Build baseline LMFRNet and apply optional architectural modifiers."""
    model = LMFRNet(num_classes=num_classes, act=act)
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
]
