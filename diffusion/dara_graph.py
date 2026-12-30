"""Query-independent spatial graph and feature propagation for DARA."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BaseGraph:
    node_count: int
    u: np.ndarray
    v: np.ndarray
    affinity: np.ndarray

    def __post_init__(self):
        if (self.u.ndim != 1 or self.u.shape != self.v.shape or
                self.u.shape != self.affinity.shape or
                not np.issubdtype(self.u.dtype, np.integer) or
                not np.issubdtype(self.v.dtype, np.integer)):
            raise ValueError("Expected one-dimensional edge endpoints and affinities")
        if (np.any(self.u < 0) or np.any(self.u >= self.v) or
                np.any(self.v >= self.node_count) or
                not np.isfinite(self.affinity).all() or
                np.any(self.affinity < 0) or np.any(self.affinity > 1)):
            raise ValueError("Invalid base graph")
        keys = self.u.astype(np.int64) * self.node_count + self.v
        if np.any(keys[1:] <= keys[:-1]):
            raise ValueError("Base edges must be sorted and unique")


@torch.no_grad()
def build_base_graph(xyz, dino, k=32, sigma_d=.5):
    if type(k) is not int or k < 1 or not math.isfinite(sigma_d) or sigma_d <= 0:
        raise ValueError("Expected positive k and sigma_d")
    if xyz.shape != (len(dino), 3) or dino.ndim != 2:
        raise ValueError("Expected matching [N,3] centers and [N,D] DINO features")
    if not torch.isfinite(xyz).all() or not torch.isfinite(dino).all():
        raise ValueError("Nonfinite graph inputs")
    n = len(dino)
    if n < 2:
        empty = np.empty(0, dtype=np.int32)
        return BaseGraph(n, empty, empty, np.empty(0, dtype=np.float32))
    k = min(k, n - 1)
    centers = xyz.detach().cpu().numpy()
    tree = cKDTree(centers)
    keys = np.empty(n * k, dtype=np.int64)
    for start in range(0, n, 32768):
        stop = min(start + 32768, n)
        _, neighbors = tree.query(centers[start:stop], k=k + 1)
        rows = np.arange(start, stop)[:, None]
        # When coordinates coincide, cKDTree can return k+1 other IDs.
        other = neighbors != rows
        take = other & (other.cumsum(axis=1) <= k)
        sources = np.broadcast_to(rows, neighbors.shape)[take]
        targets = neighbors[take]
        keys[start*k:stop*k] = np.minimum(sources, targets) * n + np.maximum(sources, targets)
    keys = np.unique(keys)
    u, v = (keys // n).astype(np.int32), (keys % n).astype(np.int32)
    h = F.normalize(dino.float(), dim=1, eps=1e-8)
    affinity = np.empty(len(u), dtype=np.float32)
    # Bound the edge-by-feature gather regardless of DINO dimensionality.
    block = max(1, min(65536, 4_000_000 // dino.shape[1]))
    for start in range(0, len(u), block):
        stop = min(start + block, len(u))
        left = torch.from_numpy(u[start:stop]).to(h.device)
        right = torch.from_numpy(v[start:stop]).to(h.device)
        dist_sq = (h[left] - h[right]).square().sum(dim=1)
        affinity[start:stop] = torch.exp(-dist_sq / (2 * sigma_d**2)).cpu().numpy()
    return BaseGraph(n, u, v, affinity)


def row_normalized_affinity(graph, device, eps=1e-8):
    rows = np.concatenate([graph.u, graph.v])
    cols = np.concatenate([graph.v, graph.u])
    data = np.tile(graph.affinity, 2)
    adj = csr_matrix((data, (rows, cols)), shape=(graph.node_count, graph.node_count))
    degree = np.asarray(adj.sum(axis=1)).ravel()
    adj.data /= np.repeat(degree + eps, np.diff(adj.indptr))
    return torch.sparse_csr_tensor(
        adj.indptr, adj.indices, adj.data, size=adj.shape, device=device
    )


@torch.no_grad()
def propagate_clip(clip, graph, enabled=True, alpha=.2, iterations=2):
    if (type(iterations) is not int or iterations < 0 or
            not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError("Invalid propagation parameters")
    if clip.ndim != 2 or len(clip) != graph.node_count or not torch.isfinite(clip).all():
        raise ValueError("Invalid initial CLIP features")
    if not enabled or iterations == 0 or not len(clip):
        return clip
    affinity = row_normalized_affinity(graph, clip.device)
    initial = clip.float()
    anchor = (1 - alpha) * initial
    current = initial
    # Chunk the feature columns to bound the sparse multiplication workspace.
    for _ in range(iterations):
        update = torch.empty_like(current)
        for start in range(0, current.shape[1], 64):
            cols = slice(start, start + 64)
            update[:, cols] = torch.sparse.mm(affinity, current[:, cols].contiguous())
        update.mul_(alpha).add_(anchor)
        current = F.normalize(update, dim=1, eps=1e-8)
    return current
