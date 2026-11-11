import argparse
import json
import tempfile
import unittest
import warnings
from pathlib import Path
import numpy as np
import torch
from utils.dara_gate import strict_config,select_support
from utils.dara_scannet import validate_gt_alignment,full_scene_predictions,score_full_scene
from utils.dara_artifacts import PixelCache


class CompletionContracts(unittest.TestCase):
    def test_five_modes_and_filter_identities(self):
        keys=set()
        for mode in ('baseline','ray','core','dual','absolute'):
            for drop in (0,.25,.5,.75):
                cfg=strict_config(dict(mode=mode,ray_absolute=.01,support_drop_fraction=drop))
                self.assertEqual(len(select_support(torch.ones(8),drop)),8-int(8*drop))
                keys.add(cfg['experiment_name'])
                if mode=='absolute':
                    self.assertEqual((cfg['ray_gate'],cfg['core_gate'],cfg['ray_threshold']),(True,False,0.))
        self.assertEqual(len(keys),20)
        self.assertEqual(select_support(torch.empty(0),.5).numel(),0)
        self.assertEqual(select_support(torch.zeros(3),1.).numel(),0)
        for fraction in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):select_support(torch.ones(4),fraction)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            strict_config(dict(ray_absolute=.6,core_coverage=.4))
            self.assertTrue(any('redundant' in str(w.message) for w in seen))

    def test_scannet_abstention_does_not_shrink_denominator(self):
        features=torch.eye(3)
        support=torch.tensor([1.,1.,0.])
        pred=full_scene_predictions(features,support,torch.tensor([0,2]),torch.eye(3))
        self.assertEqual(pred.tolist(),[1,0,0])
        score=score_full_scene(torch.tensor([1,2,3]),torch.ones(3),pred)
        self.assertEqual(score['valid_gt_vertices'],3)
        self.assertEqual(score['missing_predictions_on_valid_gt'],2)
        self.assertAlmostEqual(score['miou'],1/3,places=6)
        self.assertAlmostEqual(score['mean_class_accuracy'],1/3,places=6)
        empty=full_scene_predictions(features,support,torch.empty(0,dtype=torch.int64),torch.eye(3))
        self.assertEqual(empty.tolist(),[0,0,0])
        self.assertEqual(score_full_scene(torch.tensor([1,2,3]),torch.ones(3),empty)['miou'],0.)
        # Existing opacity ignore remains the only extra GT suppression.
        self.assertEqual(score_full_scene(torch.tensor([1,2,3]),torch.tensor([1.,.05,1.]),pred)['valid_gt_vertices'],2)

    def test_same_length_permuted_gt_is_rejected(self):
        xyz=np.arange(12,dtype=np.float32).reshape(4,3)
        validate_gt_alignment(xyz,xyz.copy())
        with self.assertRaises(ValueError):validate_gt_alignment(xyz,xyz[::-1])

    def test_pixel_cache_reuses_only_pixels_and_rejects_corruption(self):
        cam=argparse.Namespace(image_name='real-camera',image_height=2,image_width=2)
        calls=[]
        def factory():
            calls.append(1);return [(torch.ones(3,2,2),cam)]
        with tempfile.TemporaryDirectory() as tmp:
            a=PixelCache(tmp,{'input':'fixture'},[cam],factory)
            self.assertEqual(len(list(a)),1)
            b=PixelCache(tmp,{'input':'fixture'},[cam],lambda:self.fail('No extractor needed on pixel cache hit'))
            self.assertEqual(len(list(b)),1)
            self.assertEqual(calls,[1])
            np.save(a.path/'00000.npy',np.zeros((3,2,2),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,'corrupted'):list(b)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class CompletionCUDAContracts(unittest.TestCase):
    def test_config_modes_and_ratios_reach_actual_solver(self):
        from tests import test_dara_gate as gt
        from utils.solver import uplifting
        gt.CUDAContract.setUpClass()
        fixture=gt.CUDAContract();g,cam,p,params=fixture.fixture()
        for mode in ('baseline','ray','core','dual','absolute'):
            for drop in (0,.25,.5,.75):
                cfg=strict_config(dict(mode=mode,ray_absolute=.01,support_drop_fraction=drop))
                f,keep,a=uplifting([(torch.tensor(p),cam)],g,implementation='strict_v1',return_audit=True,
                    **{k:cfg[k] for k in ('ray_gate','core_gate','ray_threshold','ray_absolute','core_coverage','support_drop_fraction')})
                _,expected_support,expected_stats=gt.oracle(*params,p,ray=cfg['ray_gate'],core=cfg['core_gate'],tr=cfg['ray_threshold'])
                np.testing.assert_allclose(a['support'].cpu(),expected_support.ravel(),rtol=3e-5,atol=1e-5)
                self.assertEqual(a['counts']['dual_pass'],int(expected_stats[3]))
                self.assertEqual(len(keep),4-int(4*drop))
                self.assertTrue(torch.isfinite(f).all())

    def test_stale_and_wrong_extension_are_rejected(self):
        from unittest.mock import patch
        import diff_gaussian_rasterization as d
        from utils.dara_artifacts import local_extension_info
        with patch.object(d,'__file__','/tmp/old_extension/__init__.py'):
            with self.assertRaisesRegex(RuntimeError,'THIS repository'):local_extension_info()
        with patch('utils.dara_artifacts.compiled_source_hashes',return_value={}):
            with self.assertRaisesRegex(RuntimeError,'Stale'):local_extension_info()

    def test_single_node_graph_is_finite_and_explicit(self):
        from diffusion.clip import GraphDiffusionCLIP
        g=argparse.Namespace(_xyz=torch.zeros(1,3,device='cuda'))
        graph=GraphDiffusionCLIP(gaussian=g,render_fn=None,cameras=[],logdir=None,
            num_neighbors=64,num_iterations=2,feature_bandwidth=.5,load_dino=None,
            dino_features=torch.zeros(1,3,device='cuda'),reliable_support=torch.ones(1,device='cuda'),
            support_view_count=2,relev=torch.ones(1,1,device='cuda'),reg_bandwidth=2,logreg=.001)
        out=graph()
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(graph.degenerate_queries,[0])
        self.assertEqual(tuple(graph.knn_neighbor_indices.shape),(1,1))


class SAMProtocolContract(unittest.TestCase):
    def test_repeat_only_sam_and_average_original_metrics(self):
        from script.eval_dara_strict import StrictLUDVIGCLIP
        model=StrictLUDVIGCLIP.__new__(StrictLUDVIGCLIP)
        model.n_runs=3;model.use_sam=True;model.save=True
        saved=[]
        def method(save):
            saved.append(save);return (len(saved),2*len(saved),3*len(saved),0)
        mean,runs=model.evaluate_repeated(method)
        self.assertEqual(mean,(2.,4.,6.))
        self.assertEqual(saved,[True,False,False])
        model.use_sam=False;saved.clear()
        self.assertEqual(len(model.evaluate_repeated(method)[1]),1)


class ChunkedGraphContract(unittest.TestCase):
    def test_distances_equal_original_across_chunk_boundary(self):
        from diffusion.clip import GraphDiffusionCLIP
        from diffusion.base import GraphDiffusion
        model=GraphDiffusionCLIP.__new__(GraphDiffusionCLIP)
        model.reliable_support=torch.ones(4101)
        generator=torch.Generator().manual_seed(4)
        features=torch.randn(4101,7,generator=generator)
        model.knn_neighbor_indices=torch.randint(4101,(4101,5),generator=generator).numpy()
        GraphDiffusion.precompute_similarities(model,features)
        original=model.similarities.clone()
        model.precompute_similarities(features)
        self.assertTrue(torch.equal(model.similarities,original))
