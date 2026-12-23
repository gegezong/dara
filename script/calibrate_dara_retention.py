"""Match an absolute threshold to Dual association count using only geometry."""
import argparse,json
from pathlib import Path
import torch
from utils.dara_artifacts import local_extension_info,file_hash
from utils.dara_cameras import load_cameras
from utils.dara_experiments import match_count
from utils.dara_gate import STAT_NAMES,geometry_hash
from gaussiansplatting.scene import GaussianModel

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--views',nargs='+',required=True)
    p.add_argument('--height',type=int,default=192);p.add_argument('--width',type=int,default=256)
    p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out)
    if out.exists():raise FileExistsError(out)
    extension=local_extension_info();root=Path('dataset/lerf_ovs')/a.scene
    source=root/'gs/point_cloud/iteration_30000/point_cloud.ply';g=GaussianModel(0);g.load_ply(str(source))
    cams=load_cameras(root,a.height,a.width,names=a.views)
    probe=torch.ones(1,a.height,a.width,device='cuda');n=len(g._xyz)
    def measure(ray,core,tr,ta,k=.8):
        rows=[];support=torch.zeros(n,1,device='cuda');num=torch.zeros_like(support)
        for cam in cams:
            num.zero_();s=torch.zeros_like(support)
            counts=g.apply_weights(cam,num,s,probe,implementation='strict_v1',ray_gate=ray,core_gate=core,
                                   ray_threshold=tr,ray_absolute=ta,core_coverage=k)
            support+=s
            rows.append(dict(view=cam.image_name,counts=dict(zip(STAT_NAMES,counts.cpu().tolist())),mass=float(s.double().sum())))
        return dict(views=rows,count=sum(r['counts']['dual_pass'] for r in rows),mass=float(support.double().sum()),
                    positive_support=int((support>0).sum()),support_quantiles=torch.quantile(support.flatten(),torch.tensor([0.,.25,.5,.75,.9,.99,1.],device='cuda')).cpu().tolist())
    modes={m:measure(r,c,.1,0) for m,r,c in [('baseline',False,False),('ray',True,False),('core',False,True),('dual',True,True)]}
    matched=match_count(lambda t:measure(True,False,0,t)['count'],modes['dual']['count'])
    modes['matched']=measure(True,False,0,matched['threshold']);modes['absolute']=measure(True,False,0,.01)
    # Representative mechanism-only sensitivity, fixed in advance; no GT used.
    sensitivity={}
    for k in [.8,.9,.95,.99]:
        for region,ta in [('below',0.),('equal',1-k),('above',min(1.,2*(1-k)))]:
            ray=measure(True,False,.1,ta,k);dual=measure(True,True,.1,ta,k)
            rejected=ray['count']-dual['count']
            if region!='below':assert rejected==0
            sensitivity[f'{k}_{region}']=dict(kappa=k,tau_a=ta,ray_count=ray['count'],dual_count=dual['count'],
                R_core=rejected/ray['count'] if ray['count'] else None,
                R_mass=(ray['mass']-dual['mass'])/ray['mass'] if ray['mass'] else None)
    out.write_text(json.dumps(dict(scene=a.scene,resolution=[a.height,a.width],views=a.views,modes=modes,
        match=matched,sensitivity=sensitivity,geometry_sha256=geometry_hash(g),source_sha256=file_hash(source),
        extension=extension,kind='geometry diagnostic; not semantic correspondence accuracy'),indent=2)+'\n')
if __name__=='__main__':main()
