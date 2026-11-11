"""Read existing camera conventions without constructing/training a new scene."""
import json
import tempfile
from pathlib import Path
from gaussiansplatting.scene.camera_scene import CamScene
from gaussiansplatting.scene.dataset_readers import readCamerasFromTransforms
from gaussiansplatting.utils.camera_utils import cameraList_load


def load_cameras(root, height, width, names=None, max_views=None):
    root=Path(root)
    if (root/'sparse').exists():
        cameras=CamScene(str(root),h=height,w=width).cameras
    else:
        data=json.loads((root/'transforms_train.json').read_text())
        frames=sorted(data['frames'],key=lambda f:Path(f['file_path']).stem)
        if names:
            by_name={Path(f['file_path']).stem:f for f in frames}
            frames=[by_name[n] for n in names]
        if max_views:frames=frames[:max_views]
        data['frames']=frames
        with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as f:
            json.dump(data,f);f.flush()
            infos=readCamerasFromTransforms(str(root),f.name,True,'.jpg')
        cameras=cameraList_load(infos,height,width)
    cameras=sorted(cameras,key=lambda c:str(c.image_name))
    if names:
        if len(set(names))!=len(names):raise ValueError('Duplicate camera IDs')
        by_name={str(c.image_name):c for c in cameras};cameras=[by_name[n] for n in names]
    if max_views:
        if max_views<1:raise ValueError('max_views must be positive')
        cameras=cameras[:max_views]
    if not cameras:raise ValueError('Empty camera selection')
    return cameras
