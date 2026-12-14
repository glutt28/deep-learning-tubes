"""Declarative experiment preset templates for LMFRNet."""

BASELINE_DEFAULTS = {
    'dataset': 'cifar10',
    'conv': 'standard',
    'act': 'relu',
    'growth_rate': [24, 24, 24, 24],
    'block_config': [3, 4, 8, 3],
    'se': False,
    'se_reduction': 16,
    'label_smoothing': 0.0,
    'cutout_length': None,  # Auto per dataset: 16 (cifar10), 8 (cifar100)
}

EXPERIMENTS = {
    'c10-baseline': {
        'description': 'CIFAR-10 paper baseline (ReLU, standard conv)',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'relu',
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c10-silu': {
        'description': 'CIFAR-10 with Full SiLU activation',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'silu',
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c10-ls': {
        'description': 'CIFAR-10 with Label Smoothing (0.1)',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'relu',
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
    'c10-silu-ls': {
        'description': 'CIFAR-10 with SiLU + Label Smoothing (0.1)',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'silu',
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
    'c100-baseline': {
        'description': 'CIFAR-100 baseline (ReLU, Cutout 8px)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'label_smoothing': 0.0,
        'cutout_length': 8,
    },
    'c100-ls': {
        'description': 'CIFAR-100 Exp A: ReLU + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'label_smoothing': 0.1,
        'cutout_length': 8,
    },
    'c100-silu': {
        'description': 'CIFAR-100 Exp B: Full SiLU activation',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'silu',
        'label_smoothing': 0.0,
        'cutout_length': 8,
    },
    'c100-silu-ls': {
        'description': 'CIFAR-100 Exp C: SiLU + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'silu',
        'label_smoothing': 0.1,
        'cutout_length': 8,
    },
    'c100-depthwise': {
        'description': 'CIFAR-100 Depthwise Separable 3x3 (ReLU, Cutout 16px)',
        'dataset': 'cifar100',
        'conv': 'depthwise',
        'act': 'relu',
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-depthwise-ls': {
        'description': 'CIFAR-100 Depthwise Separable 3x3 + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'depthwise',
        'act': 'relu',
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
    'c100-depthwise-silu-ls': {
        'description': 'CIFAR-100 Depthwise + SiLU + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'depthwise',
        'act': 'silu',
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
    'c10-se': {
        'description': 'CIFAR-10 with Squeeze-and-Excitation (reduction=16)',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'relu',
        'se': True,
        'se_reduction': 16,
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-se': {
        'description': 'CIFAR-100 with Squeeze-and-Excitation (reduction=16, Cutout 16px)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'se': True,
        'se_reduction': 16,
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-se-ls': {
        'description': 'CIFAR-100 with SE (reduction=16) + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'se': True,
        'se_reduction': 16,
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
    'c10-gr16': {
        'description': 'CIFAR-10 with reduced growth_rate=16 (~50% fewer params)',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'relu',
        'growth_rate': [16, 16, 16, 16],
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-gr16': {
        'description': 'CIFAR-100 with reduced growth_rate=16 (~50% fewer params, Cutout 16px)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'growth_rate': [16, 16, 16, 16],
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-gr16-ls': {
        'description': 'CIFAR-100 with growth_rate=16 + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'growth_rate': [16, 16, 16, 16],
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
    'c10-bc2352': {
        'description': 'CIFAR-10 with reduced depth block_config=[2,3,5,2] (12 blocks)',
        'dataset': 'cifar10',
        'conv': 'standard',
        'act': 'relu',
        'block_config': [2, 3, 5, 2],
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-bc2352': {
        'description': 'CIFAR-100 with reduced depth block_config=[2,3,5,2] (~48% fewer params, Cutout 16px)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'block_config': [2, 3, 5, 2],
        'label_smoothing': 0.0,
        'cutout_length': 16,
    },
    'c100-bc2352-ls': {
        'description': 'CIFAR-100 with block_config=[2,3,5,2] + Label Smoothing (0.1)',
        'dataset': 'cifar100',
        'conv': 'standard',
        'act': 'relu',
        'block_config': [2, 3, 5, 2],
        'label_smoothing': 0.1,
        'cutout_length': 16,
    },
}


def format_growth_rate(gr) -> str:
    if not gr:
        return '24'
    return str(gr[0]) if len(set(gr)) == 1 else ','.join(str(x) for x in gr)


def format_block_config(bc) -> str:
    if not bc:
        return '3,4,8,3'
    return ','.join(str(x) for x in bc)


def format_experiments_table() -> str:
    header = (
        f"{'Experiment':24s} | {'Dataset':8s} | {'Conv':9s} | "
        f"{'Act':4s} | {'GR':4s} | {'Blocks':7s} | {'SE':3s} | {'LS':4s} | {'Cutout':6s} | Description"
    )
    sep = '-' * len(header)
    lines = [header, sep]
    for name, cfg in EXPERIMENTS.items():
        se_flag = 'yes' if cfg.get('se', False) else 'no'
        gr_str = format_growth_rate(cfg.get('growth_rate', [24, 24, 24, 24]))
        bc_str = format_block_config(cfg.get('block_config', [3, 4, 8, 3]))
        lines.append(
            f"{name:24s} | {cfg['dataset']:8s} | {cfg['conv']:9s} | "
            f"{cfg['act']:4s} | {gr_str:>4s} | {bc_str:>7s} | {se_flag:3s} | {cfg['label_smoothing']:4.1f} | "
            f"{str(cfg['cutout_length']):>6s} | {cfg['description']}"
        )
    return '\n'.join(lines)
