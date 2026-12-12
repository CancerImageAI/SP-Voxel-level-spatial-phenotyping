"""The SP graph network: message passing over the tumour voxel graph, mean||max readout,
and a classification head (class logits) or a Cox head (one log-risk per tumour).

Edge attributes are [cosine similarity of the two voxels' features, normalised spatial
distance]. SP uses GINE layers, which add a learned projection of the edge attributes to
every message. Other layer types are kept for ablations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GATv2Conv, GCNConv, GINConv, GINEConv, SAGEConv,
                                TransformerConv, global_max_pool, global_mean_pool)

EDGE_DIM = 2
GNN_TYPES = ('gine', 'gin', 'sage', 'gcn', 'gat', 'transformer')


def _gin_mlp(hidden_dim):
    return nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2),
                         nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))


class TumorEncoder(nn.Module):
    """Voxel graph -> graph embedding of size 2 * hidden_dim (mean and max pooling)."""

    def __init__(self, in_dim, hidden_dim=64, num_layers=3, dropout=0.3, gnn_type='gine',
                 attn_heads=4):
        super().__init__()
        if gnn_type not in GNN_TYPES:
            raise ValueError(f'gnn_type must be one of {GNN_TYPES}, not {gnn_type!r}')
        if gnn_type in ('gat', 'transformer') and hidden_dim % attn_heads:
            raise ValueError('hidden_dim must be divisible by attn_heads')
        self.gnn_type = gnn_type
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                        nn.GELU())
        self.edge_proj = nn.Linear(EDGE_DIM, hidden_dim) if gnn_type == 'gine' else None
        head_dim = hidden_dim // attn_heads
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            if gnn_type == 'gine':
                conv = GINEConv(_gin_mlp(hidden_dim), train_eps=True, edge_dim=hidden_dim)
            elif gnn_type == 'gin':
                conv = GINConv(_gin_mlp(hidden_dim), train_eps=True)
            elif gnn_type == 'sage':
                conv = SAGEConv(hidden_dim, hidden_dim)
            elif gnn_type == 'gcn':
                conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True)
            elif gnn_type == 'gat':
                conv = GATv2Conv(hidden_dim, head_dim, heads=attn_heads, edge_dim=EDGE_DIM,
                                 dropout=dropout, concat=True)
            else:
                conv = TransformerConv(hidden_dim, head_dim, heads=attn_heads, edge_dim=EDGE_DIM,
                                       dropout=dropout, beta=True, concat=True)
            self.convs.append(conv)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def node_embeddings(self, x, edge_index, edge_attr):
        h = self.input_proj(x)
        edge_h = self.edge_proj(edge_attr) if self.edge_proj is not None else None
        for conv, norm in zip(self.convs, self.norms):
            if self.gnn_type == 'gine':
                h = conv(h, edge_index, edge_attr=edge_h)
            elif self.gnn_type == 'gcn':
                h = conv(h, edge_index, edge_weight=edge_attr[:, 0].clamp(min=0.0))
            elif self.gnn_type in ('gat', 'transformer'):
                h = conv(h, edge_index, edge_attr=edge_attr)
            else:
                h = conv(h, edge_index)
            h = self.dropout(F.gelu(norm(h)))
        return h

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.node_embeddings(x, edge_index, edge_attr)
        return torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1)


def _head(hidden_dim, out_dim, dropout):
    return nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim),
                         nn.Dropout(dropout), nn.GELU(), nn.Linear(hidden_dim, out_dim))


class SPClassifier(nn.Module):
    """SP with a classification head: returns class logits (batch, n_classes)."""

    def __init__(self, in_dim, n_classes, hidden_dim=64, num_layers=3, dropout=0.3,
                 gnn_type='gine', attn_heads=4):
        super().__init__()
        self.encoder = TumorEncoder(in_dim, hidden_dim, num_layers, dropout, gnn_type, attn_heads)
        self.head = _head(hidden_dim, n_classes, dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        return self.head(self.encoder(x, edge_index, edge_attr, batch))


class SPSurvival(nn.Module):
    """SP with a Cox head: returns one log-risk per tumour (batch,); higher = higher risk."""

    def __init__(self, in_dim, hidden_dim=64, num_layers=3, dropout=0.3, gnn_type='gine',
                 attn_heads=4):
        super().__init__()
        self.encoder = TumorEncoder(in_dim, hidden_dim, num_layers, dropout, gnn_type, attn_heads)
        self.head = _head(hidden_dim, 1, dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        return self.head(self.encoder(x, edge_index, edge_attr, batch)).squeeze(-1)


def build_model(task, in_dim, params, n_classes=None):
    kw = dict(hidden_dim=int(params['hidden_dim']), num_layers=int(params['num_layers']),
              dropout=float(params['dropout']), gnn_type=params.get('gnn_type', 'gine'),
              attn_heads=int(params.get('attn_heads', 4)))
    if task == 'classification':
        return SPClassifier(in_dim, n_classes, **kw)
    return SPSurvival(in_dim, **kw)


class FocalLoss(nn.Module):
    """Class-weighted focal loss (an option of the classification search)."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer('weight', weight, persistent=False)

    def forward(self, logits, targets):
        log_pt = F.log_softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1 - log_pt.exp()) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()
