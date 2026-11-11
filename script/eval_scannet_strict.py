"""Evaluate a strict bundle on ALL original ScanNet GT vertices, with explicit abstention."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from plyfile import PlyData
from gaussiansplatting.scene import GaussianModel
from utils.dara_artifacts import file_hash,local_extension_info,runtime_sources
from utils.dara_semantics import load_bundle
from utils.dara_scannet import TARGET_IDS,nyu40_dict,validate_gt_alignment,full_scene_predictions,score_full_scene


@torch.no_grad()
def evaluate(scene,bundle,out,text_features='assets/text_features.json',smoke=False):
    local_extension_info()
    root=Path('dataset/scannet')/scene
    source=root/'gs/point_cloud/iteration_30000/point_cloud.ply'
    gtfile=root/f'{scene}_vh_clean_2.labels.ply'
    g=GaussianModel(0);g.load_ply(str(source))
    f,s,keep,audit=load_bundle(bundle,g)
    gt=PlyData.read(gtfile)['vertex']
    xyz=np.stack([gt[k] for k in ('x','y','z')],1)
    validate_gt_alignment(g._xyz.detach().cpu().numpy(),xyz)
    text=json.loads(Path(text_features).read_text())
    embeds=torch.tensor([text[nyu40_dict[i]] for i in TARGET_IDS],dtype=torch.float32,device=f.device)
    if f.shape[1]!=embeds.shape[1]:raise ValueError('Text/feature channel mismatch')
    pred=full_scene_predictions(f,s,keep,embeds)
    scores=score_full_scene(torch.tensor(np.asarray(gt['label']).astype(np.int64),device=f.device),g.get_opacity.reshape(-1),pred)
    path=Path(out)
    if path.exists():raise FileExistsError('Refusing to overwrite evaluation: '+str(path))
    path.mkdir(parents=True)
    np.save(path/'predictions_full.npy',pred.cpu().numpy())
    np.save(path/'semantic_indices.npy',keep.cpu().numpy())
    scores.update(runtime_sources=runtime_sources(['script/eval_scannet_strict.py','utils/dara_scannet.py','script/eval_scannet.py','utils/dara_semantics.py']),scene=scene,bundle=str(Path(bundle).resolve()),kind='real smoke test, NOT paper performance' if smoke else 'strict evaluation',
                  feature_shape=list(f.shape),retained=len(keep),finite_features=bool(torch.isfinite(f).all()),
                  original_vertices=len(pred),gt_xyz_order_exact=True,bundle_audit_sha256=file_hash(Path(bundle)/'audit.json'),
                  gt_sha256=file_hash(gtfile),text_features_sha256=file_hash(text_features),
                  source_sha256=file_hash(source),extension=audit['extension'],
                  prediction_sha256=file_hash(path/'predictions_full.npy'))
    (path/'evaluation.json').write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')
    print(json.dumps(scores,indent=2));return scores


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--bundle',required=True)
    p.add_argument('--out',required=True);p.add_argument('--text_features',default='assets/text_features.json')
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    evaluate(a.scene,a.bundle,a.out,a.text_features,a.smoke)

if __name__=='__main__':main()
