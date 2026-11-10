"""Read-only inventory of existing local datasets/configs; no benchmark selection."""
import hashlib
import json
from pathlib import Path
import numpy as np
from plyfile import PlyData
import yaml


def main():
    out={'note':'Observed repository state, not a new experiment matrix','configs':{},'lerf':[],'scannet':[]}
    for path in ['configs/lerf_clip.yaml','configs/lerf_dinov2.yaml','configs/lerf_eval.yaml',
                 'configs/lerf_eval_sam.yaml','configs/opengaussian_scannet.yaml']:
        p=Path(path); out['configs'][path]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'values':yaml.safe_load(p.read_text())}
    for root in sorted(Path('dataset/lerf_ovs').iterdir()):
        if not (root/'gs').is_dir(): continue
        labels=[]
        for p in sorted((Path('dataset/lerf_ovs/label')/root.name).rglob('*.json')):
            data=json.loads(p.read_text())
            if 'info' in data: labels.append({'file':str(p),'image':data['info'].get('name'),'height':data['info'].get('height'),'width':data['info'].get('width'),'objects':len(data.get('objects',[]))})
        out['lerf'].append({'scene':root.name,'input_ply_exists':(root/'gs/point_cloud/iteration_30000/point_cloud.ply').exists(),'annotations':labels})
    for root in sorted(Path('dataset/scannet').iterdir()):
        if not root.is_dir(): continue
        row={'scene':root.name,'splits':{}}
        for split in ('train','test'):
            p=root/f'transforms_{split}.json'
            a=json.loads(p.read_text())
            row['splits'][split]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'count':len(a['frames']),
                                  'file_paths':[f['file_path'] for f in a['frames']],
                                  'intrinsics':{k:v for k,v in a.items() if k!='frames'}}
        row['split_overlap_count']=len(set(row['splits']['train']['file_paths']) & set(row['splits']['test']['file_paths']))
        ply=root/'gs/point_cloud/iteration_30000/point_cloud.ply'; gt=root/f'{root.name}_vh_clean_2.labels.ply'
        p= PlyData.read(ply)['vertex']; t=PlyData.read(gt)['vertex']
        row.update(gaussians=len(p),labels=len(t),language_feature_files=len(list((root/'language_features').glob('*_f.npy'))))
        row['xyz_same_order_exact']=len(p)==len(t) and all(np.array_equal(p[a],t[a]) for a in ('x','y','z'))
        row['max_abs_xyz_error']=max(float(np.max(np.abs(p[a]-t[a]))) for a in ('x','y','z')) if len(p)==len(t) else None
        row['head_language_shapes']={}
        for f in sorted((root/'language_features').glob('*.npy'))[:2]:
            v=np.load(f,mmap_mode='r'); row['head_language_shapes'][str(f)]={'shape':list(v.shape),'dtype':str(v.dtype)}
        out['scannet'].append(row)
    Path('reports/audit_evidence/project_inventory.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ('note',)},indent=2))
    for r in out['lerf']: print('LERF',r['scene'],'annotations',len(r['annotations']))
    for r in out['scannet']: print('ScanNet',r['scene'],r['gaussians'],r['labels'],'xyz_equal',r['xyz_same_order_exact'],'max_error',r['max_abs_xyz_error'],'train/test',r['splits']['train']['count'],r['splits']['test']['count'],'overlap',r['split_overlap_count'])

if __name__=='__main__': main()
