import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tests import test_dara_gate as gate_tests
from utils.dara_gate import geometry_hash

@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class PipelineContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gate_tests.CUDAContract.setUpClass()

    def test_config_to_saved_bundle_graph_and_evaluation_render(self):
        from ludvig_base import LUDVIGBase
        from ludvig_uplift import LUDVIGUplift
        from utils.dara_semantics import load_bundle,semantic_copy,scatter_semantics
        from diffusion.clip import GraphDiffusionCLIP
        from gaussiansplatting.arguments import PipelineParams
        from script.eval_dara_strict import StrictLUDVIGCLIP
        from gaussiansplatting.gaussian_renderer import render
        fixture=gate_tests.CUDAContract()
        g,cam,_,_=fixture.fixture(opacities=[.1]*24)
        n=len(g._xyz)
        g._features_dc=torch.zeros(n,1,3,device='cuda')
        g._features_rest=torch.zeros(n,0,3,device='cuda')
        g.max_radii2D=torch.zeros(n,device='cuda')
        before=geometry_hash(g)
        def init(model,cfg):
            model.gaussian=g; model.colmap_cameras=[cam,cam]
            model.colmap_dir='diagnostic'; model.img_height=9; model.img_width=9
            model.background_tensor=torch.zeros(3,device='cuda')
            model.pipe=PipelineParams(argparse.ArgumentParser())
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image
            Image.new('RGB',(9,9)).save(Path(tmp)/'synthetic.png')
            cfg={'pixel_cache':str(Path(tmp)/'pixels'),'dst_dir':tmp,'tag':'synthetic/dino','dara':{'implementation':'strict_v1','ray_absolute':.01},
                 'feature':{'name':'tests.audit_dataset.AuditDataset','directory':tmp}}
            args=argparse.Namespace(config=cfg,tag=None,load_ply=None,save_visualizations=False)
            with patch.object(LUDVIGUplift,'init_gaussians',init):
                m=LUDVIGUplift(args); m.uplift(); m.save()
            f,s,keep,audit=load_bundle(m.logdir,g)
            from utils.config import Config
            saved_config=Config(str(Path(m.logdir)/'config.yaml'))
            self.assertEqual(saved_config['dara'],dict(m.config['dara']))
            self.assertEqual(saved_config['feature'],dict(m.config['feature']))
            self.assertEqual(len(keep),12)
            self.assertEqual(audit['counts']['dual_pass'],audit['counts']['ray_pass']-audit['counts']['ray_pass_core_reject'])
            self.assertEqual(geometry_hash(g),before)
            semantic=semantic_copy(g,keep)
            # Exercise the actual graph implementation with deterministic text-score probes.
            rel=torch.stack([torch.linspace(.1,.9,len(keep),device='cuda'),torch.linspace(.9,.1,len(keep),device='cuda')])
            torch.manual_seed(5)
            dino=torch.rand(len(keep),10,device='cuda')
            graph=GraphDiffusionCLIP(gaussian=semantic,render_fn=lambda *a: self.fail('support must not be recomputed'),
                cameras=[cam,cam],logdir=tmp,num_neighbors=3,num_iterations=3,feature_bandwidth=.5,
                load_dino=None,dino_features=dino,reliable_support=s[keep],relev=rel,
                reg_bandwidth=2,logreg=None)
            torch.testing.assert_close(graph.Z,s[keep,None]/2)
            values=graph()
            self.assertTrue(torch.isfinite(values).all())
            self.assertEqual(tuple(values.shape),(12,2))
            from diffusion.qsg_cut import QSGCut
            cut=QSGCut(graph,solver_edges_per_node=2)(rel,values.T,prompts=['first','second'])
            self.assertEqual(tuple(cut.shape),tuple(rel.shape))
            self.assertTrue(torch.isfinite(cut).all())
            ev=StrictLUDVIGCLIP.__new__(StrictLUDVIGCLIP)
            ev.gaussian=semantic; ev.render_gaussian=g; ev.semantic_indices=keep
            ev.pipe=m.pipe; ev.background_tensor=m.background_tensor
            # Three channels exercise the exact final evaluator renderer.
            colors=torch.cat([values,values[:,:1]],1)
            actual=ev.render(colors,cam)
            full=scatter_semantics(colors,keep,n)
            expected=render(cam,g,m.pipe,m.background_tensor,override_color=full)['render']
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.assertEqual(geometry_hash(g),before)
            # No historical feature file can silently masquerade as strict_v1.
            data=json.loads((Path(m.logdir)/'audit.json').read_text())
            data['geometry_sha256']='wrong-order'
            (Path(m.logdir)/'audit.json').write_text(json.dumps(data))
            with self.assertRaises(ValueError): load_bundle(m.logdir,g)

if __name__=='__main__': unittest.main(verbosity=2)
