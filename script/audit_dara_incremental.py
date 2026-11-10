"""Small diagnostic only: conditional Core rejection by count AND original weight."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import torch
import yaml
import diff_gaussian_rasterization as rasterizer
from gaussiansplatting.scene import GaussianModel
from gaussiansplatting.scene.camera_scene import CamScene
from gaussiansplatting.scene.dataset_readers import readCamerasFromTransforms
from gaussiansplatting.utils.camera_utils import cameraList_load
from gaussiansplatting.gaussian_renderer import render
from gaussiansplatting.arguments import PipelineParams
from utils.dara_gate import geometry_hash, STAT_NAMES
from utils.dara_diagnostics import core_increment


def load_diagnostic_cameras(root, views, height, width):
    if (root/'sparse').exists():
        return CamScene(str(root), h=height, w=width).cameras[:views], 'sorted COLMAP training cameras (CamScene eval=False)'
    source=root/'transforms_train.json'
    data=json.loads(source.read_text()); data['frames']=data['frames'][:views]
    # Use the repository parser unchanged; only the diagnostic frame count is reduced.
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json') as f:
        json.dump(data,f); f.flush()
        infos=readCamerasFromTransforms(str(root), f.name, True, '.jpg')
    return cameraList_load(infos,height,width), 'first transforms_train.json frames, repository Blender parser'


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scene',required=True)
    p.add_argument('--config',required=True,help='Existing repository YAML supplying tau_r and kappa')
    p.add_argument('--ray_absolute',type=float,required=True,help='Explicit diagnostic tau_a, NOT a proposed default')
    p.add_argument('--views',type=int,required=True)
    p.add_argument('--height',type=int,required=True)
    p.add_argument('--width',type=int,required=True)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    if not 1 <= args.views <= 3: p.error('Mechanism audit is limited to 1–3 views')
    if not 0 <= args.ray_absolute <= 1: p.error('Invalid diagnostic tau_a')
    root=Path(args.scene); config=yaml.safe_load(Path(args.config).read_text())
    tr=float(config['dara']['ray_threshold']); k=float(config['dara']['core_coverage'])
    cameras,selection=load_diagnostic_cameras(root,args.views,args.height,args.width)
    if len(cameras)!=args.views: raise ValueError('Not all requested diagnostic cameras loaded')
    source=root/'gs/point_cloud/iteration_30000/point_cloud.ply'
    g=GaussianModel(0); g.load_ply(str(source)); before=geometry_hash(g)
    pipe=PipelineParams(argparse.ArgumentParser()); bg=torch.zeros(3,device='cuda')
    probe=torch.ones((1,args.height,args.width),device='cuda')
    records=[]
    for cam in cameras:
        rgb=render(cam,g,pipe,bg)['render'].clone()
        variants={}
        for label,ta in [('configured_relative_core',args.ray_absolute),('redundancy_boundary',1-k)]:
            paired={}
            for mode,r,c in [('baseline',False,False),('ray',True,False),('core',False,True),('dual',True,True)]:
                numerator=torch.zeros((len(g._xyz),1),device='cuda')
                support=torch.zeros_like(numerator)
                stats=g.apply_weights(cam,numerator,support,probe,implementation='strict_v1',
                    ray_gate=r,core_gate=c,ray_threshold=tr,ray_absolute=ta,core_coverage=k)
                torch.cuda.synchronize()
                torch.testing.assert_close(numerator,support,rtol=2e-5,atol=2e-6)
                counts=dict(zip(STAT_NAMES,stats.cpu().tolist()))
                assert counts['weight_exceeds_rho']==0
                paired[mode]=dict(counts=counts,support_mass=float(support.double().sum()),
                                  nonzero_gaussians=int((support>0).sum()))
            assert len({v['counts']['associations'] for v in paired.values()})==1
            inc=core_increment(paired['ray']['counts']['dual_pass'],paired['dual']['counts']['dual_pass'],
                               paired['ray']['support_mass'],paired['dual']['support_mass'])
            assert inc['core_extra_removed_associations']==paired['dual']['counts']['ray_pass_core_reject']
            if label=='redundancy_boundary':
                assert inc['core_extra_removed_associations']==0
                assert abs(inc['core_extra_removed_contribution_mass']) <= 2e-5+2e-4*inc['ray_contribution_mass']
            variants[label]=dict(tau_r=tr,tau_a=ta,kappa=k,modes=paired,increment=inc)
        assert torch.equal(rgb,render(cam,g,pipe,bg)['render'])
        record=dict(camera=cam.image_name,variants=variants,rgb_bitwise_unchanged=True)
        records.append(record); print(json.dumps(record),flush=True)
    summary={}
    for label in records[0]['variants']:
        rows=[r['variants'][label]['increment'] for r in records]
        summary[label]=core_increment(sum(r['ray_associations'] for r in rows),sum(r['dual_associations'] for r in rows),
                                     sum(r['ray_contribution_mass'] for r in rows),sum(r['dual_contribution_mass'] for r in rows))
    assert geometry_hash(g)==before
    result=dict(kind='mechanism diagnostic, NOT paper performance',scene=str(root),gaussians=len(g._xyz),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),geometry_unchanged=True,
        config_source=args.config,config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        original_dara_config=config['dara'],diagnostic_tau_a=args.ray_absolute,
        parameter_note='tau_r/kappa from existing YAML; tau_a explicit diagnostic; boundary derived as 1-kappa',
        selection=selection,resolution=[args.height,args.width],feature_probe='constant one, one channel',
        extension=rasterizer._C.__file__,extension_sha256=hashlib.sha256(Path(rasterizer._C.__file__).read_bytes()).hexdigest(),
        torch=torch.__version__,cuda=torch.version.cuda,per_view=records,pooled=summary)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
