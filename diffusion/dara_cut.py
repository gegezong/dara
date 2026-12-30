"""Full-graph floating-capacity Potts cut for DARA and its fixed-affinity controls."""
import math

import numpy as np
import torch
import torch.nn.functional as F

REFERENCE_TEXTS = ("object", "things", "stuff", "texture")
LERF_SCALE = 10.0
CUT_MODES = ("fixed_gc", "rm_fixed_gc", "qsg_cut")
EDGE_BLOCK_SIZE = 262144


@torch.no_grad()
def query_relevance(features, queries, references, gamma=LERF_SCALE):
    if not math.isfinite(gamma) or gamma <= 0 or len(references) != len(REFERENCE_TEXTS):
        raise ValueError("Expected a positive scale and four reference embeddings")
    features = F.normalize(features.float(), dim=1, eps=1e-8)
    queries = F.normalize(queries.float(), dim=1, eps=1e-8)
    references = F.normalize(references.float(), dim=1, eps=1e-8)
    # Sigmoid is monotonic, so the hardest reference gives the minimum probability.
    strongest_ref = (features @ references.T).amax(dim=1)
    return torch.sigmoid(gamma * ((queries @ features.T) - strongest_ref))


def pairwise_affinity(graph, relevance, query_modulation=True, edges=slice(None)):
    base = graph.affinity[edges].astype(np.float64)
    if not query_modulation:
        return base
    delta = relevance[graph.u[edges]] - relevance[graph.v[edges]]
    return base * np.exp(-np.square(delta))


def pairwise_statistics(graph, relevance, strength):
    """Sum each undirected edge once and match the query-modulated budget."""
    base_sum = float(graph.affinity.sum(dtype=np.float64))
    query_sum = math.fsum(
        float(pairwise_affinity(graph, relevance, edges=slice(start, start + EDGE_BLOCK_SIZE)).sum())
        for start in range(0, len(graph.u), EDGE_BLOCK_SIZE)
    )
    rho = query_sum / base_sum if base_sum > 0 else 0.
    return dict(edge_count=len(graph.u), base_affinity_sum=base_sum, query_affinity_sum=query_sum,
                rho_q=rho, lambda_match_q=strength * rho, lambda_base=strength)


def min_cut(graph, relevance, strength=4., query_modulation=True, eps=1e-8, *,
            mode=None, return_stats=False):
    if not math.isfinite(strength) or strength < 0 or not 0 < eps < .5:
        raise ValueError("Invalid graph cut strength or epsilon")
    mode = mode if mode is not None else "qsg_cut" if query_modulation else "fixed_gc"
    if mode not in CUT_MODES:
        raise ValueError(f"Unknown cut mode {mode}")
    p = np.asarray(relevance, dtype=np.float64)
    if (p.shape != (graph.node_count,) or not np.isfinite(p).all() or
            np.any(p < 0) or np.any(p > 1)):
        raise ValueError("Invalid graph cut relevance")
    stats = pairwise_statistics(graph, p, strength) if return_stats or mode == "rm_fixed_gc" else None
    effective_strength = stats["lambda_match_q"] if mode == "rm_fixed_gc" else strength
    if not len(p):
        selected = np.zeros(0, dtype=bool)
        if return_stats:
            return selected, dict(stats, mode=mode, lambda_effective=effective_strength,
                                  total_pairwise_capacity=0.)
        return selected
    import maxflow

    stable = np.clip(p, eps, 1 - eps)
    source_to_node = -np.log1p(-stable)
    node_to_sink = -np.log(stable)
    solver = maxflow.GraphFloat(len(p), len(graph.u) if effective_strength else 0)
    nodes = solver.add_nodes(len(p))
    solver.add_grid_tedges(nodes, source_to_node, node_to_sink)
    block_sums = []
    if effective_strength and len(graph.u):
        for start in range(0, len(graph.u), EDGE_BLOCK_SIZE):
            block = slice(start, start + EDGE_BLOCK_SIZE)
            u, v = graph.u[block], graph.v[block]
            capacity = effective_strength * pairwise_affinity(graph, p, mode == "qsg_cut", block)
            if return_stats:
                block_sums.append(float(capacity.sum()))
            solver.add_edges(u, v, capacity, capacity)
    solver.maxflow()
    # The library returns True for sink-side nodes.
    selected = ~solver.get_grid_segments(nodes)
    if return_stats:
        return selected, dict(stats, mode=mode, lambda_effective=effective_strength,
                              total_pairwise_capacity=math.fsum(block_sums))
    return selected
