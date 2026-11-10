"""LERF evaluation of strict_v1 bundles with full-scene occlusion preserved."""
import argparse
import copy
import json
from pathlib import Path
import torch
import numpy as np
import ludvig_clip
from ludvig_base import LUDVIGBase, reproducibility
from diffusion.clip import GraphDiffusionCLIP
from utils.dara_semantics import load_bundle, semantic_copy, scatter_semantics


class StrictLUDVIGCLIP(ludvig_clip.LUDVIGCLIP):
    def __init__(self, cfg):
        self.clip_bundle, self.dino_bundle = cfg.clip_bundle, cfg.dino_bundle
        # The historical parent reads this module-global namespace.
        ludvig_clip.args = cfg
        super().__init__(cfg)
        Path(self.logdir).mkdir(parents=True, exist_ok=True)
        (Path(self.logdir)/'strict_evaluation.json').write_text(json.dumps({
            'implementation':'strict_v1', 'clip_bundle':self.clip_bundle,
            'dino_bundle':self.dino_bundle, 'render_geometry':'full original 3DGS',
            'semantic_nodes':len(self.semantic_indices),
            'selection':'DINO gated support top 50%; common original IDs for CLIP and DINO',
        }, indent=2))

    def init_gaussians(self, cfg):
        super().init_gaussians(cfg)
        self.render_gaussian = self.gaussian
        clip,cs,_,ca=load_bundle(self.clip_bundle,self.gaussian)
        dino,ds,keep,da=load_bundle(self.dino_bundle,self.gaussian)
        for key in ('geometry_sha256','cameras_sha256','dara'):
            if ca[key] != da[key]:
                raise ValueError('CLIP/DINO audit mismatch: '+key)
        # Same geometry/cameras/gates imply the same support, up to atomic rounding.
        torch.testing.assert_close(cs,ds,rtol=2e-4,atol=2e-5)
        self.semantic_indices=keep
        self.semantic_clip=clip[keep]
        self.semantic_dino=dino[keep]
        self.semantic_support=ds[keep]
        self.gaussian=semantic_copy(self.render_gaussian,keep)

    def compute_relevancies(self, sem=None):
        return super().compute_relevancies(self.semantic_clip if sem is None else sem)

    def render(self, features, cam):
        full=scatter_semantics(features,self.semantic_indices,len(self.render_gaussian._xyz))
        proxy=copy.copy(self); proxy.gaussian=self.render_gaussian
        return LUDVIGBase.render(proxy,full,cam)

    def render_rgb(self, cam):
        proxy=copy.copy(self); proxy.gaussian=self.render_gaussian
        return LUDVIGBase.render_rgb(proxy,cam)

    def save_features(self, video=False):
        if self.save:
            np.save(Path(self.logdir)/'relevancies.npy', self.relev.detach().cpu().numpy())
            np.save(Path(self.logdir)/'semantic_indices.npy', self.semantic_indices.cpu().numpy())

    def run_diffusion(self):
        self.graph_diffusion=GraphDiffusionCLIP(
            gaussian=self.gaussian,render_fn=self.render,cameras=self.colmap_cameras,
            load_dino=None,dino_features=self.semantic_dino,reliable_support=self.semantic_support,
            logdir=self.logdir,eps=1e-6,relev=self.relev,**self.config.diffusion_cfg)
        self.relev=self.graph_diffusion().T
        if not torch.isfinite(self.relev).all():
            raise ValueError('Nonfinite graph output; do not report evaluation results')
        self.diffusion_relev=self.relev.clone()


def main():
    p=argparse.ArgumentParser()
    for name in ('gs_source','colmap_dir','config','clip_bundle','dino_bundle','tag'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--height',type=int,default=728)
    p.add_argument('--width',type=int,default=986)
    p.add_argument('--eval_3d',action='store_true')
    p.add_argument('--eval_3d_threshold',type=float)
    p.add_argument('--no_saving',action='store_true')
    p.set_defaults(load_ply=None,clip_features=None,dino_features=None,no_sam=True,
                   no_diffusion=False,qsg_cut=False,n_runs=1)
    cfg=p.parse_args(); reproducibility(0)
    model=StrictLUDVIGCLIP(cfg); model.evaluate()

if __name__=='__main__': main()
