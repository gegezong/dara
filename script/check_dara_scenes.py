"""Read-only camera/path compatibility for the existing LERF annotations."""
import json
from pathlib import Path
from plyfile import PlyData
from utils.dara_cameras import load_cameras

rows=[]
for label_dir in sorted(Path('dataset/lerf_ovs/label').iterdir()):
    if not label_dir.is_dir():continue
    annotations=[json.loads(p.read_text()) for p in sorted(label_dir.rglob('*.json'))]
    annotations=[v for v in annotations if 'info' in v]
    if not annotations:continue
    root=Path('dataset/lerf_ovs')/label_dir.name
    ply=root/'gs/point_cloud/iteration_30000/point_cloud.ply'
    assert ply.is_file()
    names=[Path(a['info']['name']).stem for a in annotations]
    h,w=annotations[0]['info']['height'],annotations[0]['info']['width']
    cameras=load_cameras(root,h,w,names=names)
    assert [c.image_name for c in cameras]==names
    assert all(c.image_height==h and c.image_width==w for c in cameras)
    rows.append(dict(scene=label_dir.name,gaussians=len(PlyData.read(ply)['vertex']),
                     height=h,width=w,annotated_camera_names=names,all_annotation_cameras_loaded=True))
Path('reports/completion_evidence/lerf_scene_compatibility.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
