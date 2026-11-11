"""Strict artifact identity, local-extension provenance and pixel-only cache."""
import hashlib
import json
from pathlib import Path
import subprocess
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT/'gaussiansplatting/submodules/diff-gaussian-rasterization'


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def compiled_source_hashes():
    files=list((EXTENSION/'cuda_rasterizer').glob('*.cu'))+list((EXTENSION/'cuda_rasterizer').glob('*.h'))
    files += [EXTENSION/x for x in ('rasterize_points.cu','rasterize_points.h','ext.cpp','setup.py')]
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(files)}


def local_extension_info():
    import diff_gaussian_rasterization as d
    if Path(d.__file__).resolve().parent != EXTENSION/'diff_gaussian_rasterization' or Path(d._C.__file__).resolve().parent != EXTENSION/'diff_gaussian_rasterization':
        raise RuntimeError('strict_v1 requires THIS repository extension. Set PYTHONPATH using script/build_dara_strict.sh instructions.')
    if not hasattr(d._C,'apply_weights_v2'):
        raise RuntimeError('Rebuild the strict CUDA extension')
    stamp=EXTENSION/'build/strict_build.json'
    if not stamp.exists(): raise RuntimeError('Missing build provenance; run script/build_dara_strict.sh')
    info=json.loads(stamp.read_text())
    if info['sources']!=compiled_source_hashes() or info['binary_sha256']!=file_hash(d._C.__file__):
        raise RuntimeError('Stale/changed strict CUDA extension; rebuild before running')
    if info['torch']!=torch.__version__ or info['cuda']!=torch.version.cuda:
        raise RuntimeError('Build/runtime Torch or CUDA version differs')
    return dict(info,path=d._C.__file__)


def camera_identity(cameras):
    return [dict(name=str(c.image_name),height=c.image_height,width=c.image_width,fovx=c.FoVx,fovy=c.FoVy,
                 view=c.world_view_transform.detach().cpu().tolist()) for c in cameras]


def input_manifest(feature_cfg, directory, cameras, seed):
    files={}
    for c in cameras:
        if feature_cfg['name']=='predictors.scannet.ScanNetDataset':
            d=Path(str(directory).replace('images','language_features'))
            paths=[d/(c.image_name+s) for s in ('_s.npy','_f.npy')]
        else:
            paths=sorted(Path(directory).glob(c.image_name+'.*'))
            if len(paths)!=1: raise ValueError('Ambiguous/missing input image: '+c.image_name)
        for p in paths: files[str(p.resolve())]=file_hash(p)
    for key in ('dino_ckpt','dino_cfg','clip_ckpt'):
        if feature_cfg.get(key):
            p=Path(feature_cfg[key]); files[str(p.resolve())]=file_hash(p)
    sources={}
    for folder in ('predictors','dinov2','clip_utils'):
        for p in sorted((ROOT/folder).rglob('*.py')): sources[str(p.relative_to(ROOT))]=file_hash(p)
    return dict(feature=dict(feature_cfg),directory=str(Path(directory).resolve()),cameras=camera_identity(cameras),
                seed=seed,input_files=files,extractor_sources=sources,torch=torch.__version__)


class PixelCache:
    """Only caches 2D maps. Every run still executes the CUDA gates/aggregation."""
    def __init__(self, root, manifest, cameras, factory):
        self.key=identity(manifest); self.path=Path(root)/self.key
        self.manifest=manifest; self.cameras=cameras; self.factory=factory
        self.files=[]

    def __iter__(self):
        marker=self.path/'manifest.json'
        if marker.exists():
            cached=json.loads(marker.read_text())
            if cached['input']!=self.manifest: raise ValueError('Pixel cache identity mismatch')
            if len(cached['files'])!=len(self.cameras): raise ValueError('Pixel cache view count mismatch')
            self.files=cached['files']
            for item,cam in zip(self.files,self.cameras):
                p=self.path/item['name']
                if file_hash(p)!=item['sha256']: raise ValueError('Pixel cache corrupted')
                a=np.load(p)
                if list(a.shape)!=item['shape'] or not np.isfinite(a).all(): raise ValueError('Invalid cached pixel features')
                yield torch.from_numpy(a),cam
            return
        if self.path.exists(): raise FileExistsError('Incomplete pixel cache; use a new cache root or inspect it: '+str(self.path))
        self.path.mkdir(parents=True)
        dataset=self.factory()
        count=0
        for count,(feat,cam) in enumerate(dataset,1):
            if count>len(self.cameras) or cam.image_name!=self.cameras[count-1].image_name:
                raise ValueError('Feature/camera ordering mismatch')
            feat=feat.detach().float()
            if feat.shape[-2:] != (cam.image_height,cam.image_width):
                feat=torch.nn.functional.interpolate(feat[None],size=(cam.image_height,cam.image_width),mode='bilinear',align_corners=False)[0]
            a=feat.cpu().numpy()
            if not np.isfinite(a).all(): raise ValueError('Nonfinite foundation feature')
            name=f'{count-1:05d}.npy'; np.save(self.path/name,a)
            self.files.append(dict(name=name,shape=list(a.shape),sha256=file_hash(self.path/name)))
            yield torch.from_numpy(a),cam
        if count!=len(self.cameras): raise ValueError('Feature dataset missed cameras')
        marker.write_text(json.dumps(dict(input=self.manifest,files=self.files),indent=2)+'\n')


def save_bundle(directory, gaussian, features, keep, audit, dara, extension, inputs, pixel_files, run_identity):
    """Publish a verifiable bundle; audit.json is the final completion marker."""
    from .dara_gate import geometry_hash
    path=Path(directory); path.mkdir(parents=True,exist_ok=True)
    if (path/'audit.json').exists(): raise FileExistsError('Strict bundle already complete')
    audit=dict(audit); support=audit.pop('support')
    arrays=dict(features=features, support=support, semantic_indices=keep,
                original_gaussian_ids=torch.arange(len(features),dtype=torch.int64))
    artifacts={}
    for name,value in arrays.items():
        a=value.detach().cpu().numpy(); target=path/(name+'.npy'); np.save(target,a)
        artifacts[name+'.npy']=dict(sha256=file_hash(target),shape=list(a.shape),dtype=str(a.dtype))
    gaussian.save_ply(str(path/'gaussians.ply'))
    artifacts['gaussians.ply']=dict(sha256=file_hash(path/'gaussians.ply'))
    audit.update(schema='strict_bundle_v2',dara=dara,extension=extension,input_manifest=inputs,
                 pixel_files=pixel_files,run_identity=run_identity,artifacts=artifacts,
                 feature_shape=list(features.shape),geometry_sha256=geometry_hash(gaussian),
                 git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
                 source_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in [ROOT/'utils/dara_gate.py',ROOT/'utils/solver.py',ROOT/'ludvig_uplift.py',ROOT/'utils/dara_artifacts.py']})
    temp=path/'audit.json.tmp';temp.write_text(json.dumps(audit,indent=2)+'\n');temp.rename(path/'audit.json')


def runtime_sources(paths):
    return dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
                sha256={name:file_hash(ROOT/name) for name in paths})
