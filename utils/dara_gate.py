"""DARA strict_v1 semantics; no fallback and no mutation of rendering Gaussians."""
import hashlib
import json
import math
import warnings
import torch
import torch.nn.functional as F

STAT_NAMES = ('associations', 'ray_pass', 'core_pass', 'dual_pass',
              'ray_pass_core_reject', 'weight_exceeds_rho')


def strict_config(values, args=None):
    cfg = dict(implementation='strict_v1', ray_gate=True, core_gate=True,
               ray_threshold=0.30, ray_absolute=None, core_coverage=0.40,
               support_drop_fraction=0.50, gaussian_count_threshold=None)
    cfg.update({k: v for k, v in values.items() if k in cfg})
    if args is not None:
        for key in ('ray_threshold', 'ray_absolute', 'core_coverage', 'support_drop_fraction'):
            value = getattr(args, key, None)
            if value is not None:
                cfg[key] = value
        mode = getattr(args, 'dara_mode', None) or values.get('mode')
        if mode is not None:
            cfg['ray_gate'], cfg['core_gate'] = {
                'baseline': (False, False), 'ray': (True, False),
                'core': (False, True), 'dual': (True, True), 'absolute': (True, False)}[mode]
            if mode == 'absolute': cfg['ray_threshold'] = 0.0
    if args is None and values.get('mode'):
        from argparse import Namespace
        return strict_config(values, Namespace(dara_mode=values['mode']))
    if cfg['ray_absolute'] is None:
        raise ValueError('strict_v1 requires explicit ray_absolute; the historical repository defines no tau_a')
    for key in ('ray_threshold', 'ray_absolute'):
        if not math.isfinite(cfg[key]) or not 0 <= cfg[key] <= 1:
            raise ValueError(key + ' must be finite in [0,1]')
    if not math.isfinite(cfg['core_coverage']) or not 0 < cfg['core_coverage'] <= 1:
        raise ValueError('core_coverage must be finite in (0,1]')
    if not math.isfinite(cfg['support_drop_fraction']) or not 0 <= cfg['support_drop_fraction'] <= 1:
        raise ValueError('support_drop_fraction must be in [0,1]')
    threshold = cfg['gaussian_count_threshold']
    if threshold is not None and (type(threshold) is not int or threshold < 0):
        raise ValueError('gaussian_count_threshold must be a nonnegative integer')
    if cfg['ray_gate'] and cfg['core_gate'] and cfg['ray_absolute'] >= 1-cfg['core_coverage']:
        warnings.warn('Core Gate is mathematically redundant: tau_a >= 1-kappa', RuntimeWarning)
    requested_mode = (getattr(args, 'dara_mode', None) if args else None) or values.get('mode')
    cfg['mode'] = requested_mode or ('dual' if cfg['ray_gate'] and cfg['core_gate'] else
                                  'ray' if cfg['ray_gate'] else 'core' if cfg['core_gate'] else 'baseline')
    if threshold is None:
        cfg.pop('gaussian_count_threshold')
    identity = json.dumps(cfg, sort_keys=True).encode()
    cfg['experiment_name'] = 'strict_v1_' + hashlib.sha256(identity).hexdigest()[:12]
    return cfg


def select_support(support, drop_fraction=0.5, count_threshold=None):
    """Drop floor(N*fraction), retain ties by original ID, return original order."""
    if not math.isfinite(drop_fraction) or not 0 <= drop_fraction <= 1:
        raise ValueError("drop_fraction must be in [0,1]")
    support = support.reshape(-1)
    if not torch.isfinite(support).all() or (support < 0).any():
        raise ValueError('Support must be finite and nonnegative')
    if count_threshold is not None and len(support) <= count_threshold:
        return torch.arange(len(support), device=support.device)
    n_drop = int(len(support) * drop_fraction)
    # Higher support first; equal support prefers the smaller original ID.
    keep = torch.argsort(support, descending=True, stable=True)[:len(support)-n_drop]
    return keep.sort().values


def normalize_aggregate(numerator, support, eps=1e-8):
    if not torch.isfinite(numerator).all() or not torch.isfinite(support).all():
        raise ValueError('Nonfinite aggregate')
    return F.normalize(numerator / (support.reshape(-1, 1) + eps), dim=1, eps=eps)


def geometry_hash(gaussian):
    h = hashlib.sha256()
    for key in ('_xyz', '_opacity', '_scaling', '_rotation'):
        h.update(getattr(gaussian, key).detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def uplifting_strict(loader, gaussian, resolution=None, ray_gate=True, core_gate=True,
                     ray_threshold=.30, ray_absolute=None, core_coverage=.40, support_drop_fraction=.5,
                     gaussian_count_threshold=None):
    strict_config(dict(ray_gate=ray_gate, core_gate=core_gate, ray_threshold=ray_threshold,
                       ray_absolute=ray_absolute, core_coverage=core_coverage, support_drop_fraction=support_drop_fraction,
                       gaussian_count_threshold=gaussian_count_threshold))
    from .dara_artifacts import local_extension_info
    local_extension_info()
    support = torch.zeros_like(gaussian._opacity, dtype=torch.float32)
    stats = torch.zeros(6, device=support.device, dtype=torch.int64)
    numerator = None
    camera_names = []
    camera_digest = hashlib.sha256()
    for feat, cam in loader:
        if feat.ndim == 4 and feat.shape[0] == 1:
            feat = feat[0]
        if feat.ndim != 3:
            raise ValueError('Expected pixel features [C,H,W]')
        target = resolution or (cam.image_height, cam.image_width)
        if tuple(target) != (cam.image_height, cam.image_width):
            raise ValueError('Resolution must agree with camera projection')
        feat = feat.to(device=support.device, dtype=torch.float32)
        if feat.shape[-2:] != tuple(target):
            feat = F.interpolate(feat[None], size=target, mode='bilinear', align_corners=False)[0]
        feat = feat.contiguous()
        if not torch.isfinite(feat).all():
            raise ValueError('Nonfinite input pixel features')
        if numerator is None:
            numerator = torch.zeros((len(support), len(feat)), device=support.device)
        if numerator.shape[1] != len(feat):
            raise ValueError('Channel count changed between views')
        gaussian.apply_weights(cam, numerator, support, feat, ray_gate=ray_gate,
                               core_gate=core_gate, ray_threshold=ray_threshold,
                               core_coverage=core_coverage, implementation='strict_v1',
                               ray_absolute=ray_absolute, stats=stats)
        camera_names.append(str(cam.image_name))
        camera_digest.update(str((cam.image_name, cam.image_height, cam.image_width, cam.FoVx, cam.FoVy)).encode())
        camera_digest.update(cam.world_view_transform.detach().cpu().contiguous().numpy().tobytes())
    if numerator is None:
        raise ValueError('Cannot uplift an empty camera sequence')
    for start in range(0, len(support), 32768):
        block = slice(start, start + 32768)
        numerator[block] = normalize_aggregate(numerator[block], support[block])
    features = numerator
    keep = select_support(support, support_drop_fraction, gaussian_count_threshold)
    counts = dict(zip(STAT_NAMES, stats.cpu().tolist()))
    audit = dict(implementation='strict_v1', support_drop_fraction=support_drop_fraction, counts=counts,
                 views=camera_names, cameras_sha256=camera_digest.hexdigest(), support=support.reshape(-1),
                 nonzero_support=int((support > 0).sum()),
                 input_gaussians=len(support), semantic_gaussians=len(keep),
                 core_redundant_by_bound=bool(ray_gate and core_gate and ray_absolute >= 1-core_coverage),
                 geometry_sha256=geometry_hash(gaussian))
    return features, keep, audit
