"""Real-scene mechanism audit; RGB probes are NOT foundation-feature quality metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import diff_gaussian_rasterization as rasterizer
from gaussiansplatting.scene import GaussianModel
from gaussiansplatting.scene.camera_scene import CamScene
from gaussiansplatting.gaussian_renderer import render
from gaussiansplatting.arguments import PipelineParams
from utils.dara_gate import geometry_hash, STAT_NAMES
from utils.solver import uplifting


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scene',default='dataset/lerf_ovs/figurines')
    p.add_argument('--views',type=int,default=3)
    p.add_argument('--height',type=int,default=96)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--out',default='reports/audit_evidence/real_scene.json')
    args=p.parse_args()
    root=Path(args.scene)
    g=GaussianModel(0)
    source=root/'gs/point_cloud/iteration_30000/point_cloud.ply'
    g.load_ply(str(source))
    cameras=CamScene(str(root),h=args.height,w=args.width).cameras[:args.views]
    before=geometry_hash(g)
    pipe=PipelineParams(argparse.ArgumentParser()); bg=torch.zeros(3,device='cuda')
    rgb=render(cameras[0],g,pipe,bg)['render'].clone()
    yy,xx=torch.meshgrid(torch.linspace(0,1,args.height),torch.linspace(0,1,args.width),indexing='ij')
    probe=torch.stack([xx,yy,torch.ones_like(xx)])
    records=[]
    for mode,r,c,ta,k in [('baseline',False,False,.01,.4),('ray',True,False,.01,.4),
                          ('core',False,True,.01,.4),('dual',True,True,.01,.4),
                          ('overlap',True,True,.6,.4)]:
        f,keep,a=uplifting([(probe,cam) for cam in cameras],g,implementation='strict_v1',
                           ray_gate=r,core_gate=c,ray_threshold=.3,ray_absolute=ta,
                           core_coverage=k,return_audit=True)
        support=a.pop('support')
        a.update(mode=mode,tau_r=.3,tau_a=ta,kappa=k,support_sum=float(support.sum()),
                 finite=bool(torch.isfinite(f).all()),retained=len(keep),
                 zero_support_feature_max=float(f[support==0].abs().max()) if (support==0).any() else 0.)
        if mode=='overlap': assert a['counts']['ray_pass_core_reject']==0
        assert a['counts']['weight_exceeds_rho']==0
        assert a['geometry_sha256']==before
        records.append(a)
        print(json.dumps(a),flush=True)
        del f,support
    rgb_after=render(cameras[0],g,pipe,bg)['render']
    assert torch.equal(rgb,rgb_after)
    result=dict(scene=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                probe='synthetic XY+constant maps on real geometry/cameras, not CLIP/DINO or IoU',
                resolution=[args.height,args.width],extension=rasterizer._C.__file__,
                extension_sha256=hashlib.sha256(Path(rasterizer._C.__file__).read_bytes()).hexdigest(),
                torch=torch.__version__,cuda=torch.version.cuda,geometry_unchanged=geometry_hash(g)==before,
                rgb_bitwise_unchanged=True,runs=records)
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
