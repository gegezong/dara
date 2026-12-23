"""LERF evaluation of strict_v1 bundles with full-scene occlusion preserved."""
import argparse
import copy
import json
import os
from pathlib import Path
import torch
import numpy as np
import dara_clip
from dara_base import DARABase, reproducibility
from diffusion.clip import GraphDiffusionCLIP
from utils.dara_artifacts import local_extension_info, file_hash, runtime_sources
from utils.dara_semantics import load_bundle, semantic_copy, scatter_semantics


class StrictDARAClip(dara_clip.DARAClip):
    def __init__(self, cfg):
        local_extension_info()
        self.clip_bundle, self.dino_bundle = cfg.clip_bundle, cfg.dino_bundle
        clip_audit=json.loads((Path(self.clip_bundle)/'audit.json').read_text())
        checkpoint=clip_audit['input_manifest']['feature']['clip_ckpt']
        expected=clip_audit['input_manifest']['input_files'][str(Path(checkpoint).resolve())]
        if file_hash(checkpoint)!=expected: raise ValueError('CLIP checkpoint differs from uplift source')
        previous_checkpoint=os.environ.get('DARA_CLIP_CKPT')
        os.environ['DARA_CLIP_CKPT']=checkpoint
        self.smoke_views=getattr(cfg,'smoke_views',None)
        requested_views=getattr(cfg,'eval_view_names',None)
        # The historical parent reads this module-global namespace.
        dara_clip.args = cfg
        try:
            super().__init__(cfg)
        finally:
            if previous_checkpoint is None: os.environ.pop('DARA_CLIP_CKPT',None)
            else: os.environ['DARA_CLIP_CKPT']=previous_checkpoint
        threshold=getattr(cfg,'eval_3d_threshold',None)
        if threshold is not None:
            if not self.eval_3d or not np.isfinite(threshold):
                raise ValueError('--eval_3d_threshold requires 3d protocol and a finite threshold')
            self.config['evaluation_diffusion']=dict(self.config.get('evaluation_diffusion',{}),threshold=threshold)
        if not cfg.no_sam and not self.use_sam:
            raise ValueError('--sam requires an evaluation config with an existing sam_ckpt')
        if requested_views:
            names=list(requested_views)
            missing=[name for name in names if name not in self.gt_ann]
            if missing: raise ValueError('Unknown evaluation views: '+','.join(missing))
            if len(set(names))!=len(names): raise ValueError('Duplicate evaluation views')
            self.gt_ann={name:self.gt_ann[name] for name in names}
            self.prompts=sorted({p for ann in self.gt_ann.values() for p in ann})
            self.prompt2idx={p:i for i,p in enumerate(self.prompts)}
            self.clip_model.set_positives(self.prompts)
            self.relev=self.compute_relevancies(); self.base_relev=self.relev.clone()
        elif self.smoke_views:
            names=sorted(self.gt_ann)[:self.smoke_views]
            self.gt_ann={name:self.gt_ann[name] for name in names}
            self.prompts=sorted({p for ann in self.gt_ann.values() for p in ann})
            self.prompt2idx={p:i for i,p in enumerate(self.prompts)}
            self.clip_model.set_positives(self.prompts)
            self.relev=self.compute_relevancies(); self.base_relev=self.relev.clone()
        if Path(self.logdir).exists():
            raise FileExistsError('Refusing to overwrite strict evaluation: '+self.logdir)
        Path(self.logdir).mkdir(parents=True)
        (Path(self.logdir)/'strict_evaluation.json').write_text(json.dumps({
            'implementation':'strict_v1',
            'runtime_sources':runtime_sources(['script/eval_dara_strict.py','diffusion/clip.py','diffusion/base.py','dara_clip.py','utils/dara_semantics.py']),
            'clip_bundle':self.clip_bundle,
            'dino_bundle':self.dino_bundle, 'render_geometry':'full original 3DGS',
            'semantic_nodes':len(self.semantic_indices),
            'selection':'DINO gated support ranking; common original IDs for CLIP and DINO',
            'support_drop_fraction':self.dara_config['support_drop_fraction'],
            'config':dict(self.config), 'protocol':'3d' if self.eval_3d else '2d',
            'clip_audit_sha256':file_hash(Path(self.clip_bundle)/'audit.json'),
            'dino_audit_sha256':file_hash(Path(self.dino_bundle)/'audit.json'),
            'kind':'real smoke test, NOT paper performance' if self.smoke_views else 'strict evaluation',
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
        self.dara_config=da['dara']
        self.support_view_count=len(da['views'])
        self.bundle_audits=(ca,da)
        self.semantic_indices=keep
        self.semantic_clip=clip[keep]
        self.semantic_dino=dino[keep]
        self.semantic_support=ds[keep]
        self.gaussian=semantic_copy(self.render_gaussian,keep)

    def compute_relevancies(self, sem=None):
        features=self.semantic_clip if sem is None else sem
        scores=super().compute_relevancies(features)
        valid=(self.semantic_support>0)&(features.norm(dim=1)>0)
        scores[:,~valid]=0
        return scores

    def render(self, features, cam):
        full=scatter_semantics(features,self.semantic_indices,len(self.render_gaussian._xyz))
        proxy=copy.copy(self); proxy.gaussian=self.render_gaussian
        return DARABase.render(proxy,full,cam)

    def render_rgb(self, cam):
        proxy=copy.copy(self); proxy.gaussian=self.render_gaussian
        return DARABase.render_rgb(proxy,cam)

    def save_features(self, video=False):
        if self.save:
            np.save(Path(self.logdir)/'relevancies.npy', self.relev.detach().cpu().numpy())
            np.save(Path(self.logdir)/'semantic_indices.npy', self.semantic_indices.cpu().numpy())

    def run_diffusion(self):
        if len(self.semantic_indices)==0:
            self.diffusion_relev=self.relev.clone()
            self.graph_diffusion=None
            return
        self.graph_diffusion=GraphDiffusionCLIP(
            gaussian=self.gaussian,render_fn=self.render,cameras=self.colmap_cameras,
            load_dino=None,dino_features=self.semantic_dino,reliable_support=self.semantic_support,
            logdir=self.logdir,eps=1e-6,relev=self.relev,
            support_view_count=self.support_view_count,**self.config.diffusion_cfg)
        self.relev=self.graph_diffusion().T
        if not torch.isfinite(self.relev).all():
            raise ValueError('Nonfinite graph output; do not report evaluation results')
        self.diffusion_relev=self.relev.clone()

    def binarize_3d_relevancies(self, relevancies, *args, **kwargs):
        if relevancies.shape[1]==0: return torch.zeros_like(relevancies)
        return super().binarize_3d_relevancies(relevancies,*args,**kwargs)

    def run_qsg_cut(self):
        if len(self.semantic_indices)==0:
            self.relev=self.diffusion_relev.clone()
            return
        return super().run_qsg_cut()

    def evaluate_repeated(self, method):
        count=self.n_runs if self.use_sam else 1
        if count<1: raise ValueError('n_runs must be positive')
        runs=[method(save=self.save and i==0) for i in range(count)]
        return tuple(sum(float(r[j]) for r in runs)/count for j in range(3)), runs

    def evaluate(self):
        # Preserve original metric implementations and GT. Only scope is limited by --smoke_views.
        before=self.render_rgb(next(c for c in self.colmap_cameras if c.image_name in self.gt_ann))['render'].clone()
        direct,direct_runs=self.evaluate_repeated(self.evaluate_base)
        self.run_diffusion()
        refined,refined_runs=self.evaluate_repeated(self.evaluate_diffusion)
        result=dict(kind='real smoke test, NOT paper performance' if self.smoke_views else 'strict evaluation',
                    protocol='3d' if self.eval_3d else '2d',views=list(self.gt_ann),prompts=self.prompts,
                    direct=dict(iou=float(direct[0]),localization=float(direct[1]),acc_at_025=float(direct[2])),
                    diffusion=dict(iou=float(refined[0]),localization=float(refined[1]),acc_at_025=float(refined[2])),
                    graph_nodes=len(self.semantic_indices),support_view_count=self.support_view_count,
                    sam_enabled=self.use_sam,evaluation_runs=len(direct_runs),
                    direct_runs=[list(map(float,r[:3])) for r in direct_runs],
                    diffusion_runs=[list(map(float,r[:3])) for r in refined_runs],
                    degenerate_queries=getattr(self.graph_diffusion,'degenerate_queries',[]),
                    finite_relevance=bool(torch.isfinite(self.relev).all()))
        if self.use_qsg_cut:
            self.run_qsg_cut(); q=self.evaluate_qsg_cut(save=self.save)
            result['qsg_cut']=dict(iou=float(q[0]),localization=float(q[1]),acc_at_025=float(q[2]))
        after=self.render_rgb(next(c for c in self.colmap_cameras if c.image_name in self.gt_ann))['render']
        if not torch.equal(before,after): raise AssertionError('Original RGB scene changed')
        result['rgb_bitwise_unchanged']=True
        np.save(Path(self.logdir)/'semantic_indices.npy',self.semantic_indices.cpu().numpy())
        # Explicit original-ID selections, never subset-row IDs masquerading as original IDs.
        selection_cfg=self.config.get('evaluation_diffusion',{})
        selected=self.relev if self.use_qsg_cut else self.binarize_3d_relevancies(
            self.relev,cutoff=0.,thres=selection_cfg.get('thres','otsu'),
            threshold=selection_cfg.get('threshold',None))
        result['selection_export']='QSG binary mask' if self.use_qsg_cut else 'diffusion 3D threshold; auxiliary export for 2d protocol'
        np.savez_compressed(Path(self.logdir)/'selected_original_ids.npz',
            **{str(i):self.semantic_indices[selected[i]>0].cpu().numpy() for i in range(len(self.prompts))})
        (Path(self.logdir)/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        self.save_features(); print(json.dumps(result,indent=2)); return result


# Compatibility with callers of the historical strict evaluator.
StrictLUDVIGCLIP = StrictDARAClip


def main():
    p=argparse.ArgumentParser()
    for name in ('gs_source','colmap_dir','config','clip_bundle','dino_bundle','tag'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--height',type=int,default=728)
    p.add_argument('--width',type=int,default=986)
    p.add_argument('--eval_3d',action='store_true')
    p.add_argument('--eval_3d_threshold',type=float)
    p.add_argument('--no_saving',action='store_true')
    p.add_argument('--smoke_views',type=int)
    p.add_argument('--eval_view_names',nargs='+')
    p.add_argument('--qsg_cut',action='store_true')
    p.add_argument('--sam',dest='no_sam',action='store_false')
    p.add_argument('--n_runs',type=int,default=3,help='Original SAM repetition count; no-SAM runs once')
    p.set_defaults(load_ply=None,clip_features=None,dino_features=None,no_sam=True,
                   no_diffusion=False)
    cfg=p.parse_args(); reproducibility(0)
    model=StrictDARAClip(cfg); model.evaluate()

if __name__=='__main__': main()
