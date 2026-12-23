"""Explicit original-ID mapping shared by feature modalities and graph nodes."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from utils.dara_gate import geometry_hash, select_support
from utils.dara_artifacts import file_hash


def load_bundle(directory, gaussian):
    directory = Path(directory)
    audit = json.loads((directory/'audit.json').read_text())
    if audit.get('schema') != 'strict_bundle_v2':
        raise ValueError('Bundle lacks strict v2 artifact provenance; regenerate, do not relabel')
    for name,info in audit['artifacts'].items():
        if file_hash(directory/name) != info['sha256']:
            raise ValueError('Corrupted artifact: '+name)
    if audit.get('implementation') != 'strict_v1':
        raise ValueError('Historical features cannot be evaluated as strict_v1')
    if audit['geometry_sha256'] != geometry_hash(gaussian):
        raise ValueError('Feature geometry/order does not match original 3DGS')
    device = gaussian._xyz.device
    features = torch.from_numpy(np.load(directory/'features.npy')).to(device)
    support = torch.from_numpy(np.load(directory/'support.npy')).to(device)
    keep = torch.from_numpy(np.load(directory/'semantic_indices.npy')).to(device)
    n = len(gaussian._xyz)
    ids=np.load(directory/"original_gaussian_ids.npy")
    if ids.dtype != np.int64 or not np.array_equal(ids,np.arange(n,dtype=np.int64)):
        raise ValueError("Original Gaussian ID sequence is invalid")
    if features.dtype != torch.float32 or support.dtype != torch.float32 or keep.dtype != torch.int64:
        raise ValueError("Invalid strict artifact dtype")
    if list(features.shape) != audit["feature_shape"]:
        raise ValueError("Feature shape differs from manifest")
    if features.ndim != 2 or len(features) != n or support.shape != (n,):
        raise ValueError('Invalid full-scene feature/support shape')
    if not torch.isfinite(features).all() or not torch.equal(keep, select_support(support, audit["dara"]["support_drop_fraction"],
                                                                               audit["dara"].get("gaussian_count_threshold"))):
        raise ValueError('Invalid features or reliable-support index mapping')
    return features, support, keep, audit


def semantic_copy(gaussian, indices):
    """Copy only the selected semantic geometry, without changing the renderer."""
    validate_indices(indices, len(gaussian._xyz))
    semantic = copy.copy(gaussian)
    for name in ('_xyz','_opacity','_scaling','_rotation','_features_dc','_features_rest','max_radii2D'):
        value = getattr(gaussian, name)
        setattr(semantic, name, value.detach()[indices].clone())
    return semantic


def scatter_semantics(values, indices, count):
    if values.ndim != 2 or len(values) != len(indices):
        raise ValueError('Semantic rows must match retained original Gaussian IDs')
    validate_indices(indices, count)
    full = values.new_zeros((count, values.shape[1]))
    full[indices] = values
    return full


def validate_indices(indices, count):
    if indices.ndim != 1 or indices.dtype != torch.int64 or (indices < 0).any() or (indices >= count).any() or len(indices.unique()) != len(indices):
        raise ValueError('Invalid or duplicate original Gaussian IDs')
