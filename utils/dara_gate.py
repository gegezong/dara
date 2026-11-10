"""DARA strict_v1 semantics; no fallback and no mutation of rendering Gaussians."""
import hashlib
import json
import math
import torch
import torch.nn.functional as F

STAT_NAMES = ('associations', 'ray_pass', 'core_pass', 'dual_pass',
              'ray_pass_core_reject', 'weight_exceeds_rho')


def strict_config(values, args=None):
    cfg = dict(implementation='strict_v1', ray_gate=True, core_gate=True,
               ray_threshold=0.30, ray_absolute=None, core_coverage=0.40,
               support_drop_fraction=0.50)
    cfg.update({k: v for k, v in values.items() if k in cfg})
    if args is not None:
        for key in ('ray_threshold', 'ray_absolute', 'core_coverage'):
            value = getattr(args, key, None)
            if value is not None:
                cfg[key] = value
        mode = getattr(args, 'dara_mode', None)
        if mode is not None:
            cfg['ray_gate'], cfg['core_gate'] = {
                'baseline': (False, False), 'ray': (True, False),
                'core': (False, True), 'dual': (True, True)}[mode]
    if cfg['ray_absolute'] is None:
        raise ValueError('strict_v1 requires explicit ray_absolute; the historical repository defines no tau_a')
    for key in ('ray_threshold', 'ray_absolute'):
        if not math.isfinite(cfg[key]) or not 0 <= cfg[key] <= 1:
            raise ValueError(key + ' must be finite in [0,1]')
    if not math.isfinite(cfg['core_coverage']) or not 0 < cfg['core_coverage'] <= 1:
        raise ValueError('core_coverage must be finite in (0,1]')
    if cfg['support_drop_fraction'] != 0.5:
        raise ValueError('strict_v1 specifies dropping the lowest support 50%')
    identity = json.dumps(cfg, sort_keys=True).encode()
    cfg['experiment_name'] = 'strict_v1_' + hashlib.sha256(identity).hexdigest()[:12]
    return cfg


def select_support(support, drop_fraction=0.5):
    """Drop floor(N*fraction), retain ties by original ID, return original order."""
    support = support.reshape(-1)
    if not torch.isfinite(support).all() or (support < 0).any():
        raise ValueError('Support must be finite and nonnegative')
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
                     ray_threshold=.30, ray_absolute=None, core_coverage=.40):
    strict_config(dict(ray_gate=ray_gate, core_gate=core_gate, ray_threshold=ray_threshold,
                       ray_absolute=ray_absolute, core_coverage=core_coverage))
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
    features = normalize_aggregate(numerator, support)
    keep = select_support(support)
    counts = dict(zip(STAT_NAMES, stats.cpu().tolist()))
    audit = dict(implementation='strict_v1', counts=counts,
                 views=camera_names, cameras_sha256=camera_digest.hexdigest(), support=support.reshape(-1),
                 nonzero_support=int((support > 0).sum()),
                 input_gaussians=len(support), semantic_gaussians=len(keep),
                 core_redundant_by_bound=bool(ray_gate and core_gate and ray_absolute >= 1-core_coverage),
                 geometry_sha256=geometry_hash(gaussian))
    return features, keep, audit
