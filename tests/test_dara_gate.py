"""Independent numerical oracle + calls into the actual local CUDA extension."""
import math
import unittest
import numpy as np
import torch
from utils.dara_gate import select_support, normalize_aggregate, strict_config


def oracle(xyz, scales, angles, opacity, pixels, ray=True, core=True, tr=.3, ta=.01, k=.4):
    c, h, w = pixels.shape
    total = np.zeros((len(xyz), c), np.float64)
    support = np.zeros((len(xyz), 1), np.float64)
    stats = np.zeros(6, np.int64)
    for y in range(h):
        for x in range(w):
            associations = []
            trans = 1.
            for i in np.argsort(xyz[:, 2], kind='stable'):
                z = xyz[i, 2]
                a = angles[i]
                rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                rot3 = np.eye(3); rot3[:2,:2] = rot
                tx,ty = np.clip(xyz[i,:2]/z, -1.3, 1.3)
                jac = np.array([[w/2/z,0,-w/2*tx/z],[0,h/2/z,-h/2*ty/z]])
                cov = jac @ rot3 @ np.diag(scales[i]**2) @ rot3.T @ jac.T + np.eye(2)*.3
                center = np.array([(xyz[i,0]/z+1)*w/2-.5,(xyz[i,1]/z+1)*h/2-.5])
                delta = np.array([x,y])-center
                rho = math.exp(-.5 * delta @ np.linalg.inv(cov) @ delta)
                alpha = min(.99, opacity[i]*rho)
                if alpha < 1/255:
                    continue
                next_trans = trans * (1-alpha)
                if next_trans < 1e-4:
                    break
                associations.append((i, trans*alpha, rho))
                trans = next_trans
            maximum = max([t[1] for t in associations], default=0)
            for i, weight, rho in associations:
                r = not ray or (weight >= tr*maximum and weight >= ta)
                co = not core or rho >= 1-k
                stats += [1, r, co, r and co, r and not co, weight > rho+1e-6]
                if r and co:
                    total[i] += weight*pixels[:, y, x]
                    support[i] += weight
    return total, support, stats


class CPUContract(unittest.TestCase):
    def test_filter_ties_small_scene_and_zero_support(self):
        self.assertEqual(select_support(torch.tensor([0., 2., 2., 0., 1.])).tolist(), [1,2,4])
        self.assertEqual(select_support(torch.zeros(4)).tolist(), [0,1])
        self.assertEqual(select_support(torch.tensor([1.])).tolist(), [0])

    def test_safe_normalization_and_channel_axis(self):
        out = normalize_aggregate(torch.tensor([[3.,4.],[0.,0.]]), torch.tensor([2.,0.]))
        torch.testing.assert_close(out, torch.tensor([[.6,.8],[0.,0.]]))
        self.assertTrue(torch.isfinite(out).all())
        with self.assertRaises(ValueError):
            normalize_aggregate(torch.tensor([[float('nan')]]), torch.ones(1))

    def test_config_exact_identity_validation(self):
        a = strict_config({'ray_threshold':.101,'ray_absolute':.01})
        b = strict_config({'ray_threshold':.104,'ray_absolute':.01})
        self.assertNotEqual(a['experiment_name'], b['experiment_name'])
        with self.assertRaisesRegex(ValueError, 'explicit ray_absolute'):
            strict_config({})
        for bad in (float('nan'), float('inf'), -1, 2):
            with self.assertRaises(ValueError):
                strict_config({'ray_absolute':bad})

    def test_random_overlap_theorem(self):
        gen = torch.Generator().manual_seed(12)
        rho = torch.rand(10000, generator=gen)
        weight = rho*torch.rand(10000, generator=gen)*torch.rand(10000, generator=gen)
        for k in (.2,.4,.8,1.):
            self.assertFalse(((weight >= 1-k) & (rho < 1-k)).any())


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class CUDAContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import diff_gaussian_rasterization as d
        from pathlib import Path
        expected = Path(__file__).resolve().parents[1]/'gaussiansplatting/submodules/diff-gaussian-rasterization'
        if not Path(d.__file__).resolve().is_relative_to(expected):
            raise RuntimeError('Tests must import the audited repository extension')
        if not hasattr(d._C, 'apply_weights_v2'):
            raise RuntimeError('Build audited CUDA extension first')
        from gaussiansplatting.scene.gaussian_model import GaussianModel
        from gaussiansplatting.scene.cameras import Simple_Camera
        cls.model_class, cls.camera_class = GaussianModel, Simple_Camera

    def fixture(self, channels=3, h=9, w=9, opacities=None):
        op = np.array(opacities if opacities is not None else [.05,.8,.65,.4], dtype=np.float32)
        n = len(op)
        xyz = np.zeros((n,3),np.float32); xyz[:,2] = np.arange(n)+2
        scales = np.tile(np.array([.65,.18,.2],np.float32),(n,1))
        angles = np.arange(n)*.6
        g = self.model_class(0)
        g._xyz = torch.tensor(xyz,device='cuda')
        g._opacity = torch.logit(torch.tensor(op[:,None],device='cuda'))
        g._scaling = torch.tensor(np.log(scales),device='cuda')
        rotation = np.stack([np.cos(angles/2),np.zeros(n),np.zeros(n),np.sin(angles/2)],1)
        g._rotation = torch.tensor(rotation,device='cuda',dtype=torch.float32)
        cam = self.camera_class(0,np.eye(3),np.zeros(3),math.pi/2,math.pi/2,h,w,'synthetic',0)
        pixels = np.arange(channels*h*w,dtype=np.float32).reshape(channels,h,w)/max(h*w,1)+.2
        return g,cam,pixels,(xyz,scales,angles,op)

    def run_cuda(self,g,cam,pixels,**kwargs):
        # Explicit fixture parameter, not a production default.
        kwargs.setdefault('ray_absolute', .01)
        a=torch.zeros((len(g._xyz),len(pixels)),device='cuda')
        s=torch.zeros((len(g._xyz),1),device='cuda')
        stats=g.apply_weights(cam,a,s,torch.tensor(pixels,device='cuda'),**kwargs)
        torch.cuda.synchronize()
        return a.cpu().numpy(),s.cpu().numpy(),None if stats is None else stats.cpu().numpy()

    def test_all_modes_anisotropy_rotation_full_ray_max(self):
        g,cam,p,params=self.fixture()
        for r,co in ((False,False),(True,False),(False,True),(True,True)):
            actual=self.run_cuda(g,cam,p,implementation='strict_v1',ray_gate=r,core_gate=co,ray_absolute=.01)
            expected=oracle(*params,p,ray=r,core=co)
            for a,e in zip(actual,expected):
                np.testing.assert_allclose(a,e,rtol=3e-5,atol=1e-5)

    def test_complete_ray_across_cuda_batches(self):
        g,cam,p,params=self.fixture(h=1,w=1,opacities=[.004]*300+[.8])
        a=self.run_cuda(g,cam,p,implementation='strict_v1',core_gate=False,ray_absolute=0.)
        e=oracle(*params,p,core=False,ta=0.)
        for x,y in zip(a,e): np.testing.assert_allclose(x,y,rtol=3e-5,atol=1e-6)
        self.assertEqual(a[2][3],1)
        self.assertGreater(a[1][-1,0],0)

    def test_off_axis_projected_covariance(self):
        g,cam,p,params=self.fixture()
        params[0][:,0]=.35; params[0][:,1]=-.2
        g._xyz=torch.tensor(params[0],device='cuda')
        a=self.run_cuda(g,cam,p,implementation='strict_v1',ray_absolute=.01)
        e=oracle(*params,p)
        for x,y in zip(a,e): np.testing.assert_allclose(x,y,rtol=3e-5,atol=1e-5)

    def test_multiple_pass_absolute_inclusive_and_occlusion(self):
        g,cam,p,params=self.fixture(h=1,w=1,opacities=[.05,.6,.7])
        actual=self.run_cuda(g,cam,p,implementation='strict_v1',core_gate=False,ray_threshold=.3,ray_absolute=.1)
        expected=oracle(*params,p,core=False,tr=.3,ta=.1)
        for a,e in zip(actual,expected):
            np.testing.assert_allclose(a,e,rtol=1e-5,atol=1e-6)
        self.assertEqual(int(actual[2][3]),2) # Not winner-takes-all; early .05 rejected.
        g,cam,p,_=self.fixture(h=1,w=1,opacities=[.5,.5])
        _,s,_=self.run_cuda(g,cam,p,implementation='strict_v1',core_gate=False,ray_threshold=.5,ray_absolute=.25)
        np.testing.assert_allclose(s[:,0],[.5,.25])

    def test_legacy_fallbacks_remain_separate(self):
        g,cam,p,_=self.fixture(channels=1,h=1,w=1,opacities=[.05,.8,.65])
        _,old,_=self.run_cuda(g,cam,p,ray_gate=True,core_gate=False,ray_threshold=.3)
        _,new,_=self.run_cuda(g,cam,p,implementation='strict_v1',ray_gate=True,
                            core_gate=False,ray_threshold=.3,ray_absolute=0.)
        self.assertEqual(int((old>0).sum()),3)
        self.assertEqual(int((new>0).sum()),1)
        g,cam,p,_=self.fixture(channels=1)
        _,baseline,_=self.run_cuda(g,cam,p,ray_gate=False,core_gate=False)
        _,fallback,_=self.run_cuda(g,cam,p,ray_gate=False,core_gate=True,core_coverage=.001)
        _,strict,_=self.run_cuda(g,cam,p,implementation='strict_v1',ray_gate=False,
                               core_gate=True,core_coverage=.001)
        np.testing.assert_allclose(fallback,baseline,rtol=2e-5)
        self.assertLess(strict.sum(),fallback.sum())

    def test_support_channel_invariant_and_legacy_bug_preserved(self):
        g,cam,p,_=self.fixture()
        _,s,_=self.run_cuda(g,cam,p,implementation='strict_v1',ray_gate=False,core_gate=False)
        _,single,_=self.run_cuda(g,cam,p[:1].copy(),implementation='strict_v1',ray_gate=False,core_gate=False)
        _,legacy,_=self.run_cuda(g,cam,p,ray_gate=False,core_gate=False)
        np.testing.assert_allclose(s,single,rtol=2e-5)
        np.testing.assert_allclose(legacy,3*s,rtol=2e-5)

    def test_core_no_fallback_and_redundancy(self):
        g,cam,p,params=self.fixture()
        for ta,k in ((.6,.4),(.2,.8),(.01,.4)):
            a=self.run_cuda(g,cam,p,implementation='strict_v1',ray_absolute=ta,core_coverage=k)
            e=oracle(*params,p,ta=ta,k=k)
            for x,y in zip(a,e): np.testing.assert_allclose(x,y,rtol=3e-5,atol=1e-5)
            if ta>=1-k: self.assertEqual(int(a[2][4]),0)
        _,_,stats=self.run_cuda(g,cam,p,implementation='strict_v1',ray_gate=False,core_coverage=.01)
        self.assertLess(stats[3],stats[0])

    def test_alpha_cutoff_and_early_termination(self):
        g,cam,p,params=self.fixture(h=1,w=1,opacities=[.001,.99,.99,.9])
        # Float32 termination around exactly 1e-4 is not stable: compare sums,
        # using a fixture with the second opacity safely away from the boundary.
        params[3][2]=.98; g._opacity[2]=torch.logit(torch.tensor(.98,device='cuda'))
        a=self.run_cuda(g,cam,p,implementation='strict_v1',ray_gate=False,core_gate=False)
        e=oracle(*params,p,ray=False,core=False)
        for x,y in zip(a,e): np.testing.assert_allclose(x,y,rtol=2e-5,atol=1e-6)

    def test_multiview_solver_and_no_geometry_mutation(self):
        from utils.solver import uplifting
        g,cam,p,params=self.fixture()
        original={k:getattr(g,k).clone() for k in ('_xyz','_opacity','_scaling','_rotation')}
        features,keep,audit=uplifting([(torch.tensor(p),cam),(torch.tensor(2*p),cam)],g,
                                     implementation='strict_v1',ray_absolute=.01,return_audit=True)
        n,s,_=oracle(*params,p)
        expected=normalize_aggregate(torch.tensor(3*n),torch.tensor(2*s))
        np.testing.assert_allclose(features.cpu(),expected,rtol=2e-5,atol=1e-5)
        np.testing.assert_allclose(audit['support'].cpu(),(2*s).ravel(),rtol=2e-5,atol=1e-5)
        self.assertEqual(len(keep),2)
        for k,v in original.items(): torch.testing.assert_close(getattr(g,k),v,rtol=0,atol=0)
        with self.assertRaises(ValueError):
            uplifting([],g,implementation='strict_v1')

if __name__=='__main__': unittest.main(verbosity=2)
