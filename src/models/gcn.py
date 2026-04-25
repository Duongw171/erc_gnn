import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


class MultimodalGCN(nn.Module):
    """
    GCN with per-modality projection + LayerNorm + residual connections.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        mcfg    = cfg['model']
        t_dim   = cfg['features']['text']['dim']    # 768
        a_dim   = cfg['features']['audio']['dim']   # 768
        v_dim   = cfg['features']['video']['dim']   # 2048
        hidden  = mcfg['hidden_dim']                # 256
        n_cls   = len(cfg['dataset']['emotions'])   # 7
        dropout = mcfg['dropout']

        # Per-modality projection with normalization
        self.proj_t = nn.Sequential(
            nn.Linear(t_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.proj_a = nn.Sequential(
            nn.Linear(a_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.proj_v = nn.Sequential(
            nn.Linear(v_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.ReLU())

        # GCN layers with residual
        n_layers = mcfg['n_layers']
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(GCNConv(hidden, hidden))
            self.norms.append(nn.LayerNorm(hidden))

        self.classifier = nn.Linear(hidden, n_cls)
        self.dropout    = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        t = self.proj_t(x[:, :768])
        a = self.proj_a(x[:, 768:1536])
        v = self.proj_v(x[:, 1536:])

        x = self.fusion(torch.cat([t, a, v], dim=-1))

        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x + residual)  # residual connection
            x = self.dropout(x)

        x = self.final_norm(x)
        return self.classifier(x)


class MultimodalGAT(nn.Module):
    """
    GAT with per-modality projection + LayerNorm + residual connections.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        mcfg    = cfg['model']
        t_dim   = cfg['features']['text']['dim']
        a_dim   = cfg['features']['audio']['dim']
        v_dim   = cfg['features']['video']['dim']
        hidden  = mcfg['hidden_dim']
        n_heads = mcfg['n_heads']
        n_cls   = len(cfg['dataset']['emotions'])
        dropout = mcfg['dropout']

        self.proj_t = nn.Sequential(
            nn.Linear(t_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.proj_a = nn.Sequential(
            nn.Linear(a_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.proj_v = nn.Sequential(
            nn.Linear(v_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.ReLU())

        head_dim = hidden // n_heads
        n_layers = mcfg['n_layers']
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(GATConv(hidden, head_dim, heads=n_heads,
                                      dropout=dropout, concat=True))
            self.norms.append(nn.LayerNorm(hidden))

        self.classifier = nn.Linear(hidden, n_cls)
        self.dropout    = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        t = self.proj_t(x[:, :768])
        a = self.proj_a(x[:, 768:1536])
        v = self.proj_v(x[:, 1536:])
        x = self.fusion(torch.cat([t, a, v], dim=-1))

        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = conv(x, edge_index)
            x = norm(x)
            x = F.elu(x + residual)  # residual connection
            x = self.dropout(x)

        x = self.final_norm(x)
        return self.classifier(x)
