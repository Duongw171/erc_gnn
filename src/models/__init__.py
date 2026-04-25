from .gcn import MultimodalGCN, MultimodalGAT
from .mlp import BaselineMLP


def build_model(cfg: dict):
    """Factory dùng cfg['model']['type']."""
    return build_model_by_name(cfg['model']['type'], cfg)


def build_model_by_name(name: str, cfg: dict):
    name = name.upper()
    if name == 'MLP':
        return BaselineMLP(cfg)
    elif name == 'GCN':
        return MultimodalGCN(cfg)
    elif name == 'GAT':
        return MultimodalGAT(cfg)
    else:
        raise ValueError(f"Unknown model: {name}")