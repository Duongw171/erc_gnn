import torch
import torch.nn as nn


class BaselineMLP(nn.Module):
    """
    Baseline MLP with LayerNorm and residual connection.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        t_dim   = cfg['features']['text']['dim']    # 768
        a_dim   = cfg['features']['audio']['dim']   # 768
        v_dim   = cfg['features']['video']['dim']   # 2048
        hidden  = cfg['model']['hidden_dim']        # 256
        n_cls   = len(cfg['dataset']['emotions'])   # 7
        dropout = cfg['model']['dropout']

        in_dim = t_dim + a_dim + v_dim

        # Modality-specific projections with normalization
        self.proj_t = nn.Sequential(
            nn.Linear(t_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj_a = nn.Sequential(
            nn.Linear(a_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj_v = nn.Sequential(
            nn.Linear(v_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Fusion + classifier
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_cls),
        )

    def forward(self, x, edge_index=None):
        # Split modalities
        t = x[:, :768]
        a = x[:, 768:1536]
        v = x[:, 1536:]

        t = self.proj_t(t)
        a = self.proj_a(a)
        v = self.proj_v(v)

        fused = self.fusion(torch.cat([t, a, v], dim=-1))
        return self.classifier(fused)