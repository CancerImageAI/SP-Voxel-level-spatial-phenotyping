"""Tumour graphs on disk -> PyTorch Geometric batches, and tumour-pooled features."""
from __future__ import annotations

import os
import zlib

import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader


def configure_device(device, cpu_threads=None, gpu_memory_fraction=None):
    if cpu_threads:
        torch.set_num_threads(max(1, int(cpu_threads)))
    dev = torch.device(device)
    if dev.type == 'cuda' and gpu_memory_fraction:
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(float(gpu_memory_fraction), index)
    return dev


def available_graphs(graph_dir):
    if not os.path.isdir(graph_dir):
        return set()
    return {f[:-3] for f in os.listdir(graph_dir) if f.endswith('.pt')}


def read_graph(graph_dir, case_id):
    return torch.load(os.path.join(graph_dir, f'{case_id}.pt'), weights_only=False)


def graph_in_dim(graph_dir, case_id):
    return int(read_graph(graph_dir, case_id)['x'].shape[1])


def subsample_graph(d, max_nodes, case_id):
    """Keep at most max_nodes nodes and the edges between them.

    The kept nodes are a random subset seeded by the case id, so a case is always
    subsampled the same way. Graphs at or below max_nodes are returned unchanged.
    """
    n = d['x'].shape[0]
    if n <= max_nodes:
        return d['x'].float(), d['edge_index'], d['edge_attr'].float(), d['pos']
    seed = zlib.crc32(str(case_id).encode('utf-8'))
    keep = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:max_nodes]
    remap = torch.full((n,), -1, dtype=torch.long)
    remap[keep] = torch.arange(max_nodes)
    edge_index = d['edge_index']
    inside = (remap[edge_index[0]] >= 0) & (remap[edge_index[1]] >= 0)
    edges = torch.stack([remap[edge_index[0][inside]], remap[edge_index[1][inside]]])
    return d['x'][keep].float(), edges, d['edge_attr'][inside].float(), d['pos'][keep]


class GraphDataset(Dataset):
    """Graphs of the given cases with their targets.

    table: DataFrame indexed by case_id with 'label' (classification) or 'time' and
    'event' (survival). With cache=True the subsampled tensors are kept in memory after
    the first epoch (fast, but needs roughly max_nodes x channels x 4 bytes per case).
    """

    _cache = {}

    def __init__(self, case_ids, table, graph_dir, task, max_nodes=15000, cache=False):
        super().__init__()
        self.case_ids = list(case_ids)
        self.table = table
        self.graph_dir = graph_dir
        self.task = task
        self.max_nodes = int(max_nodes)
        self.cache = cache

    def len(self):
        return len(self.case_ids)

    def _tensors(self, case_id):
        key = (self.graph_dir, case_id, self.max_nodes)
        t = self._cache.get(key) if self.cache else None
        if t is None:
            t = subsample_graph(read_graph(self.graph_dir, case_id), self.max_nodes, case_id)
            if self.cache:
                self._cache[key] = t
        return t

    def get(self, idx):
        case_id = self.case_ids[idx]
        x, edge_index, edge_attr, pos = self._tensors(case_id)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos)
        if self.table is not None and case_id in self.table.index:
            if self.task == 'classification':
                data.y = torch.tensor([int(self.table.at[case_id, 'label'])], dtype=torch.long)
            else:
                data.time = torch.tensor([float(self.table.at[case_id, 'time'])], dtype=torch.float32)
                data.event = torch.tensor([int(self.table.at[case_id, 'event'])], dtype=torch.long)
        data.case_id = case_id
        return data


def graph_loader(case_ids, table, graph_dir, task, batch_size, shuffle, max_nodes=15000,
                 cache=False, balanced=False):
    """DataLoader over tumour graphs. balanced=True draws class-balanced training batches.

    Shuffling uses the global torch generator, which the trainers seed (torch.manual_seed)
    right before building the model, so a run is reproducible for a given seed.
    """
    dataset = GraphDataset(case_ids, table, graph_dir, task, max_nodes=max_nodes, cache=cache)
    if shuffle and balanced and task == 'classification':
        y = table.loc[list(case_ids), 'label'].to_numpy(dtype=int)
        weights = 1.0 / np.bincount(y)[y]
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), num_samples=len(y), replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def pooled_features(graph_dir, case_ids):
    """Mean of the voxel features of each tumour (the Baseline input): (array, kept_ids)."""
    features, kept = [], []
    for case_id in case_ids:
        path = os.path.join(graph_dir, f'{case_id}.pt')
        if not os.path.exists(path):
            continue
        graph = torch.load(path, weights_only=False)
        pooled = graph.get('pooled_x')
        features.append(pooled.float().numpy() if pooled is not None
                        else graph['x'].float().mean(0).numpy())
        kept.append(case_id)
        del graph
    return np.asarray(features, dtype=np.float32), kept
