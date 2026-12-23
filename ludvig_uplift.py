import sys
import numpy as np
import torch
import os
import yaml
from time import time
from argparse import ArgumentParser
from sklearn.decomposition import PCA

from utils.solver import uplifting
from utils.config import config_to_instance
from ludvig_base import LUDVIGBase, reproducibility


class LUDVIGUplift(LUDVIGBase):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.features = None
        load_ply = self.config.get('load_ply', None)
        if 'load_ply' in cfg and cfg.load_ply:
            load_ply = cfg.load_ply
        if load_ply:
            print("Loading gaussians from", load_ply)
            self.gaussian.load_ply(
                os.path.join(self.config.dst_dir, self.scene, load_ply)
            )
        self.save_visualizations = 'save_visualizations' in cfg and cfg.save_visualizations

        # DARA configuration. YAML values are used by default and can be
        # overridden from the command line for quick ablation experiments.
        dara_cfg = self.config.get('dara', {}) or {}
        self.dara_config = {
            'ray_gate': bool(dara_cfg.get('ray_gate', True)),
            'core_gate': bool(dara_cfg.get('core_gate', True)),
            'ray_threshold': float(dara_cfg.get('ray_threshold', 0.30)),
            'core_coverage': float(dara_cfg.get('core_coverage', 0.40)),
            'ray_min_support': 5,
            'ray_floor': 0.05,
            'core_min_support': 6,
            'support_fallback': True,
        }

        implementation = getattr(cfg, 'dara_implementation', None) or dara_cfg.get('implementation', 'legacy')
        if implementation not in ('legacy', 'strict_v1'):
            raise ValueError('Unknown DARA implementation: ' + implementation)
        self.implementation = implementation
        self.seed = getattr(cfg, 'seed', 0)
        self.pixel_cache_root = getattr(cfg, 'pixel_cache', None) or self.config.get('pixel_cache', 'logs/dara_pixel_cache')
        self.max_views = getattr(cfg, 'max_views', None) or self.config.get('max_views')
        self.view_names = getattr(cfg, 'view_names', None) or self.config.get('view_names')
        if implementation == 'strict_v1' and load_ply:
            raise ValueError('strict_v1 must uplift on the original full 3DGS, without --load_ply')
        cli_mode = getattr(cfg, 'dara_mode', None)
        if cli_mode is not None:
            mode_map = {
                'baseline': (False, False),
                'ray': (True, False),
                'core': (False, True),
                'dual': (True, True),
                'absolute': (True, False),
            }
            self.dara_config['ray_gate'], self.dara_config['core_gate'] = mode_map[cli_mode]
        if getattr(cfg, 'ray_threshold', None) is not None:
            self.dara_config['ray_threshold'] = float(cfg.ray_threshold)
        if getattr(cfg, 'core_coverage', None) is not None:
            self.dara_config['core_coverage'] = float(cfg.core_coverage)

        if not (0.0 <= self.dara_config['ray_threshold'] <= 1.0):
            raise ValueError('DARA ray_threshold must be in [0, 1].')
        if not (0.0 < self.dara_config['core_coverage'] <= 1.0):
            raise ValueError('DARA core_coverage must be in (0, 1].')

        if self.dara_config['ray_gate'] and self.dara_config['core_gate']:
            dara_mode = 'dual'
        elif self.dara_config['ray_gate']:
            dara_mode = 'ray-only'
        elif self.dara_config['core_gate']:
            dara_mode = 'core-only'
        else:
            dara_mode = 'baseline'
        self.dara_config['mode'] = dara_mode

        # Automatically isolate outputs for different DARA modes / thresholds.
        # Examples:
        #   baseline/
        #   ray_t030_sp/
        #   core_k040_sp/
        #   dual_t030_k040_sp/
        def _fmt_ablation_value(value):
            return f"{int(round(float(value) * 100)):03d}"

        if dara_mode == 'baseline':
            experiment_name = 'baseline'
        elif dara_mode == 'ray-only':
            experiment_name = (
                f"ray_t{_fmt_ablation_value(self.dara_config['ray_threshold'])}_sp"
            )
        elif dara_mode == 'core-only':
            experiment_name = (
                f"core_k{_fmt_ablation_value(self.dara_config['core_coverage'])}_sp"
            )
        else:
            experiment_name = (
                f"dual_t{_fmt_ablation_value(self.dara_config['ray_threshold'])}"
                f"_k{_fmt_ablation_value(self.dara_config['core_coverage'])}_sp"
            )

        if cli_mode == 'absolute' and self.implementation != 'strict_v1':
            raise ValueError('absolute mode requires strict_v1')
        if self.implementation == 'strict_v1':
            from utils.dara_gate import strict_config
            self.dara_config = strict_config(dara_cfg, cfg)
            experiment_name = self.dara_config['experiment_name']
            dara_mode = self.dara_config['mode']
        self.dara_config['experiment_name'] = experiment_name
        self.config['dara'] = dict(self.dara_config)

        # LUDVIGBase has already created the base log directory.
        # Append the DARA experiment name so each ablation has its own
        # config.yaml / gaussians.ply / features.npy / visualizations.
        self.logdir = os.path.join(self.logdir, experiment_name)

        print(
            '[DARA] mode={} | ray_gate={} (tau_r={:.4f}) | core_gate={} (kappa={:.4f})'.format(
                dara_mode,
                self.dara_config['ray_gate'],
                self.dara_config['ray_threshold'],
                self.dara_config['core_gate'],
                self.dara_config['core_coverage'],
            )
        )
        print(f"[DARA] output directory: {self.logdir}")
        if self.implementation == 'strict_v1':
            from utils.dara_artifacts import local_extension_info
            self.extension_info = local_extension_info()

    def init_gaussians(self, cfg):
        impl = getattr(cfg, 'dara_implementation', None) or self.config.get('dara', {}).get('implementation', 'legacy')
        if impl != 'strict_v1':
            return super().init_gaussians(cfg)
        from utils.dara_cameras import load_cameras
        from gaussiansplatting.scene import GaussianModel
        from gaussiansplatting.arguments import PipelineParams
        self.colmap_dir=cfg.colmap_dir
        self.img_height,self.img_width=cfg.height,cfg.width
        self.gaussian=GaussianModel(0)
        source=cfg.gs_source
        if os.path.isdir(source):
            files=sorted(f for f in os.listdir(source) if f.endswith('.ply'))
            if len(files)!=1: raise ValueError('Specify one exact original PLY')
            source=os.path.join(source,files[0])
        self.gaussian.load_ply(source)
        self.gaussian.max_radii2D=torch.zeros(len(self.gaussian._xyz),device='cuda')
        self.colmap_cameras=load_cameras(self.colmap_dir,cfg.height,cfg.width,
            getattr(cfg,'view_names',None) or self.config.get('view_names'),
            getattr(cfg,'max_views',None) or self.config.get('max_views'))
        self.background_tensor=torch.zeros(3,device='cuda')
        self.pipe=PipelineParams(ArgumentParser())
        self.render_cameras=None
        print(len(self.gaussian._xyz), 'original Gaussians; strict read-only scene loading')

    def uplift(self):
        """Initialize the dataset and uplift the feature maps it generates."""
        if self.config.get("feature", None) is None:
            return
        elif isinstance(self.config.feature, str):
            if self.implementation == 'strict_v1':
                raise ValueError('strict_v1 cannot relabel cached historical features; extract pixel features anew')
            feature_path = os.path.join(self.config.dst_dir, self.scene, self.config.feature)
            print("Loading features from", feature_path)
            self.features = torch.from_numpy(np.load(feature_path)).cuda()
            return self.features
        t0 = time()
        print("Uplifting features...")
        feature_cfg = dict(self.config.feature)
        directory = feature_cfg.pop('directory', os.path.join(self.colmap_dir, 'images'))
        if self.implementation == 'strict_v1':
            cameras = sorted(self.colmap_cameras, key=lambda c: str(c.image_name))
            if self.view_names:
                by_name = {str(c.image_name): c for c in cameras}
                if len(set(self.view_names)) != len(self.view_names):
                    raise ValueError('Duplicate requested camera names')
                cameras = [by_name[name] for name in self.view_names]
            if self.max_views:
                if self.max_views < 1: raise ValueError('max_views must be positive')
                cameras = cameras[:self.max_views]
            if not cameras: raise ValueError('No cameras selected')
            self.colmap_cameras = cameras
        factory = lambda: config_to_instance(
            directory=directory, gaussian=self.gaussian, cameras=self.colmap_cameras,
            render_fn=self.render, scene=self.scene, height=self.img_height,
            width=self.img_width, **feature_cfg)
        if self.implementation == 'strict_v1':
            from utils.dara_artifacts import input_manifest, identity, PixelCache
            from utils.dara_gate import geometry_hash
            self.input_manifest = input_manifest(feature_cfg, directory, self.colmap_cameras, self.seed)
            self.run_identity = dict(pixel_input=identity(self.input_manifest), geometry=geometry_hash(self.gaussian),
                                     dara=self.dara_config, extension=self.extension_info['binary_sha256'])
            self.logdir = os.path.join(self.logdir, identity(self.run_identity)[:16])
            if os.path.exists(self.logdir):
                raise FileExistsError('Refusing to overwrite a strict run: '+self.logdir)
            self.pixel_dataset = PixelCache(self.pixel_cache_root, self.input_manifest, self.colmap_cameras, factory)
            loader = iter(self.pixel_dataset)
        else:
            loader = iter(factory())
        result = uplifting(
            loader,
            self.gaussian,
            prune_gaussians=self.config.get("prune_gaussians", None),
            ray_gate=self.dara_config['ray_gate'],
            core_gate=self.dara_config['core_gate'],
            ray_threshold=self.dara_config['ray_threshold'],
            core_coverage=self.dara_config['core_coverage'],
            implementation=self.implementation,
            ray_absolute=self.dara_config.get('ray_absolute', 0.0),
            return_audit=self.implementation == 'strict_v1',
            support_drop_fraction=self.dara_config.get('support_drop_fraction', .5),
            gaussian_count_threshold=self.dara_config.get('gaussian_count_threshold'),
        )
        features, self.semantic_indices = result[:2]
        if self.implementation == 'strict_v1':
            self.uplift_audit = result[2]
        if self.implementation != 'strict_v1' and self.config.get('normalize', False):
            print("l2-normalizing uplifted features.")
            features /= features.norm(dim=1, keepdim=True) + 1e-6
        print(
            f"Total time for preprocessing + uplifting {len(self.colmap_cameras)} images: {round(time()-t0)}s"
        )
        self.features = features
        return features

    def save(self):
        """Save features and visualizations or run evaluation if specified in configuration."""
        os.makedirs(self.logdir, exist_ok=True)
        if self.implementation == 'strict_v1':
            from utils.dara_artifacts import save_bundle
            save_bundle(self.logdir, self.gaussian, self.features, self.semantic_indices,
                        self.uplift_audit, self.dara_config, self.extension_info,
                        self.input_manifest, self.pixel_dataset.files, self.run_identity)
        cfg_path = os.path.join(self.logdir, "config.yaml")
        with open(cfg_path, "w") as out:
            if self.implementation == 'strict_v1':
                yaml.safe_dump(dict(self.config), out, sort_keys=False)
            else:
                yaml.dump(self.config, out)
        eval_kwargs = self.config.get("evaluation", dict())
        if "name" in eval_kwargs:
            eval_fn = config_to_instance(
                gaussian=self.gaussian,
                features=self.features,
                render_fn=self.render,
                render_rgb=self.render_rgb,
                logdir=self.logdir,
                image_dir=self.colmap_dir,
                colmap_cameras=self.colmap_cameras,
                scene=self.scene,
                height=self.img_height,
                width=self.img_width,
                **self.config.evaluation,
            )
            eval_fn()
        else:
            features = self.features
            if self.save_visualizations:
                if self.config.get('apply_pca', False):
                    print("Applying PCA to uplifted features for visualization.")
                    if self.config.get('l2norm_pca', False):
                        features = features / (features.norm(dim=1, keepdim=True) + 1e-7)
                    features = torch.from_numpy(
                        PCA(n_components=3).fit_transform(features.cpu().numpy())
                    ).cuda()
                self.save_images(features, pca=self.features.shape[1]>3, **eval_kwargs)
        if self.implementation != "strict_v1":
            self.gaussian.save_ply(os.path.join(self.logdir, "gaussians.ply"))
            np.save(os.path.join(self.logdir, "features.npy"), self.features.cpu().numpy())


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--gs_source", type=str, required=True)
    parser.add_argument("--colmap_dir", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--load_ply", type=str)
    parser.add_argument("--save_visualizations", action='store_true')
    parser.add_argument("--height", type=int, default=1199)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--tag", type=str)  #
    parser.add_argument(
        "--dara_mode",
        type=str,
        choices=["baseline", "ray", "core", "dual", "absolute"],
        default=None,
        help="Override DARA gate mode from YAML. Default YAML behavior is dual-axis.",
    )
    parser.add_argument(
        "--ray_threshold",
        type=float,
        default=None,
        help="Override DARA ray-relative contribution threshold tau_r.",
    )
    parser.add_argument(
        "--core_coverage",
        type=float,
        default=None,
        help="Override DARA projection-core coverage kappa.",
    )

    parser.add_argument('--dara_implementation', choices=['legacy', 'strict_v1'])
    parser.add_argument('--ray_absolute', type=float, default=None)
    parser.add_argument('--support_drop_fraction', type=float)
    parser.add_argument('--max_views', type=int)
    parser.add_argument('--view_names', nargs='+')
    parser.add_argument('--pixel_cache')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    reproducibility(args.seed)
    model = LUDVIGUplift(args)
    model.uplift()
    model.save()
    print("STRICT_BUNDLE=" + model.logdir)
    sys.exit()
