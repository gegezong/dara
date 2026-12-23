"""Explicit strict LERF/ScanNet runner. --smoke is diagnostic, never a paper result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['lerf','scannet'],required=True)
    p.add_argument('--scene',required=True)
    p.add_argument('--mode',choices=['baseline','ray','core','dual','absolute'],required=True)
    p.add_argument('--ray_absolute',type=float,required=True)
    p.add_argument('--ray_threshold',type=float)
    p.add_argument('--core_coverage',type=float)
    p.add_argument('--support_drop_fraction',type=float,default=.5)
    p.add_argument('--protocol',choices=['2d','3d'])
    p.add_argument('--run_tag',required=True,help='New unique output prefix; existing runs are never overwritten')
    p.add_argument('--pixel_cache',default='logs/dara_pixel_cache')
    p.add_argument('--artifact_root',help='Optional output filesystem for large strict bundles and LERF evaluations')
    p.add_argument('--uplift_view_names',nargs='+')
    p.add_argument('--eval_view_names',nargs='+')
    p.add_argument('--smoke',action='store_true',help='Exactly two uplift views, one LERF evaluation view, 192x256 uplift')
    p.add_argument('--qsg_cut',action='store_true')
    p.add_argument('--eval_config')
    p.add_argument('--sam',action='store_true')
    p.add_argument('--n_runs',type=int,default=3)
    a=p.parse_args()
    if a.dataset=='lerf' and not a.protocol:p.error('LERF requires explicit --protocol')
    if a.qsg_cut and not a.eval_config:p.error('QSG requires an explicit existing evaluation config with qsg_cut_cfg')
    if a.sam and (a.dataset!='lerf' or a.protocol!='2d' or not a.eval_config):
        p.error('SAM requires LERF 2d and an explicit evaluation config with sam_ckpt')
    if a.n_runs<1:p.error('n_runs must be positive')
    scene=ROOT/'dataset'/('lerf_ovs' if a.dataset=='lerf' else 'scannet')/a.scene
    ply=scene/'gs/point_cloud/iteration_30000/point_cloud.ply'
    if not ply.exists():p.error('Original scene PLY missing: '+str(ply))
    names=[]
    if a.dataset=='lerf':
        labels=sorted((ROOT/'dataset/lerf_ovs/label'/a.scene).rglob('*.json'))
        annotations=[json.loads(f.read_text()) for f in labels]
        annotations=[v for v in annotations if 'info' in v]
        if not annotations:p.error('No existing LERF annotations')
        h,w=annotations[0]['info']['height'],annotations[0]['info']['width']
        names=a.uplift_view_names or sorted(Path(v['info']['name']).stem for v in annotations)[:2]
    else:
        cameras=json.loads((scene/'transforms_train.json').read_text());h,w=cameras['h'],cameras['w']
    logs=ROOT/'logs/dara_pipeline'/a.scene/a.run_tag
    logs.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ);env['PYTHONPATH']=str(ROOT/'gaussiansplatting/submodules/diff-gaussian-rasterization')+os.pathsep+str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
    commands=[]
    def resolved_config(source, name):
        if not a.artifact_root:return source
        values=yaml.safe_load(Path(source).read_text())
        values['dst_dir']=str(Path(a.artifact_root).resolve())
        target=logs/(name+'.yaml');target.write_text(yaml.safe_dump(values,sort_keys=False))
        return str(target)
    def run(cmd,name):
        commands.append(cmd)
        (logs/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        print('Running',name,'log:',logs/(name+'.txt'),flush=True)
        with open(logs/(name+'.txt'),'w') as f:
            subprocess.run([sys.executable,*cmd],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        text=(logs/(name+'.txt')).read_text()
        bundle=[s.split('=',1)[1] for s in text.splitlines() if s.startswith('STRICT_BUNDLE=')]
        return bundle[-1] if bundle else None
    bundles={}
    for model in (['dinov2','clip'] if a.dataset=='lerf' else ['scannet']):
        cfg=resolved_config('configs/dara_strict_'+model+'.yaml','config_'+model)
        cmd=['ludvig_uplift.py','--config',cfg,'--gs_source',str(ply),'--colmap_dir',str(scene),
             '--tag',f'{a.scene}/{a.run_tag}/{model}','--height',str(192 if a.smoke else h),
             '--width',str(256 if a.smoke else w),'--dara_mode',a.mode,'--ray_absolute',str(a.ray_absolute),
             '--support_drop_fraction',str(a.support_drop_fraction),'--pixel_cache',a.pixel_cache]
        for key in ('ray_threshold','core_coverage'):
            if getattr(a,key) is not None:cmd+=['--'+key,str(getattr(a,key))]
        if a.smoke:
            cmd+=['--view_names',*names] if a.dataset=='lerf' else ['--max_views','2']
        bundles[model]=run(cmd,'uplift_'+model)
    if a.dataset=='scannet':
        cmd=['script/eval_scannet_strict.py','--scene',a.scene,'--bundle',bundles['scannet'],'--out',str(logs/'evaluation')]
        if a.smoke:cmd+=['--smoke']
    else:
        cmd=['script/eval_dara_strict.py','--config',resolved_config(a.eval_config or 'configs/dara_strict_eval.yaml','config_eval'),
             '--gs_source',str(ply),'--colmap_dir',str(scene),'--tag',f'{a.scene}/{a.run_tag}/evaluation_{a.protocol}',
             '--height',str(h),'--width',str(w),'--clip_bundle',bundles['clip'],'--dino_bundle',bundles['dinov2'],'--no_saving']
        if a.protocol=='3d':cmd+=['--eval_3d']
        if a.eval_view_names:cmd+=['--eval_view_names',*a.eval_view_names]
        elif a.smoke:cmd+=['--smoke_views','1']
        if a.qsg_cut:cmd+=['--qsg_cut']
        if a.sam:cmd+=['--sam','--n_runs',str(a.n_runs)]
    run(cmd,'evaluation')
    (logs/'complete.json').write_text(json.dumps(dict(kind='smoke' if a.smoke else 'strict run',bundles=bundles,arguments=vars(a)),indent=2)+'\n')
    print('Completed:',logs)

if __name__=='__main__':main()
