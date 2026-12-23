"""Independent numerical checks for the DARA paper path."""
from itertools import product
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from diffusion.dara_cut import min_cut, pairwise_affinity, query_relevance
from diffusion.dara_graph import BaseGraph, build_base_graph, propagate_clip, row_normalized_affinity
from utils.dara_gate import select_support
from utils.dara_scannet import CLASS_SETS, protocol_scores


class PaperMath(unittest.TestCase):
    def test_support_threshold_boundary(self):
        support = torch.arange(400001, dtype=torch.float32)
        self.assertEqual(len(select_support(support[:-1], .5, 400000)), 400000)
        keep = select_support(support, .5, 400000)
        self.assertEqual(len(keep), 200001)
        self.assertEqual(keep[0].item(), 200000)
        self.assertEqual(keep[-1].item(), 400000)

    def test_knn_and_rbf(self):
        xyz = torch.tensor([[0., 0, 0], [1, 0, 0], [3, 0, 0], [7, 0, 0]])
        dino = torch.tensor([[2., 0], [3, 0], [0, 3], [0, 0]])
        g = build_base_graph(xyz, dino, k=1)
        self.assertEqual(list(zip(g.u, g.v)), [(0, 1), (1, 2), (2, 3)])
        np.testing.assert_allclose(g.affinity, np.exp(-np.array([0, 2, 1]) / .5), rtol=1e-6)
        # Duplicate positions can yield a neighbor list that omits the query node.
        ties = build_base_graph(torch.zeros_like(xyz), dino, k=2)
        self.assertTrue(np.all(ties.u < ties.v))
        self.assertEqual(len(np.unique(ties.u * 4 + ties.v)), len(ties.u))
        self.assertTrue(np.all(np.bincount(np.r_[ties.u, ties.v], minlength=4) >= 2))

    def test_propagation_is_synchronous_and_anchored(self):
        graph = BaseGraph(4, np.array([0, 1]), np.array([1, 2]), np.array([.5, .25], np.float32))
        clip = F.normalize(torch.tensor([[1., 0], [1, 1], [0, 1], [0, 0]]))
        expected = torch.tensor([[0., 1, 0, 0], [2/3, 0, 1/3, 0],
                                 [0, 1, 0, 0], [0, 0, 0, 0]])
        torch.testing.assert_close(row_normalized_affinity(graph, "cpu").to_dense(), expected)
        first = F.normalize(.8 * clip + .2 * (expected @ clip), dim=1)
        second = F.normalize(.8 * clip + .2 * (expected @ first), dim=1)
        torch.testing.assert_close(propagate_clip(clip, graph), second)
        torch.testing.assert_close(propagate_clip(clip, graph, iterations=1), first)
        self.assertIs(propagate_clip(clip, graph, enabled=False), clip)

    def test_relevance_matches_four_binary_softmaxes(self):
        f, q, refs = (F.normalize(torch.randn(rows, 7, generator=torch.Generator().manual_seed(rows)))
                      for rows in (11, 3, 4))
        q_sim = (q @ f.T)[..., None].expand(-1, -1, 4)
        refs_sim = (f @ refs.T)[None].expand(3, -1, -1)
        want = (10 * torch.stack([q_sim, refs_sim], dim=-1)).softmax(-1)[..., 0].amin(-1)
        torch.testing.assert_close(query_relevance(f, q, refs), want)
        torch.testing.assert_close(query_relevance(f * 3, q * 2, refs * 4), want)

    def test_float_cut_matches_full_energy_enumeration(self):
        graph = BaseGraph(4, np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([.3, .8, .6], np.float32))
        np.testing.assert_array_equal(pairwise_affinity(graph, np.ones(4)), graph.affinity)
        for sample in (np.array([.15, .55, .51, .96]), np.array([.50001, .49999, .91, .12]),
                       *np.random.default_rng(82).uniform(.001, .999, size=(12, 4))):
            weights = pairwise_affinity(graph, sample)
            np.testing.assert_allclose(weights, graph.affinity * np.exp(-(sample[graph.u] - sample[graph.v])**2))
            self.assertTrue(np.all(weights <= graph.affinity))
            for strength, modulate in product((0., .2, 4.), (False, True)):
                pair = weights if modulate else graph.affinity
                def energy(y):
                    y = np.asarray(y, dtype=bool)
                    unary = -np.log(np.where(y, sample, 1 - sample)).sum()
                    return unary + strength * np.sum(pair * (y[graph.u] != y[graph.v]))
                selected = min_cut(graph, sample, strength, modulate)
                self.assertAlmostEqual(energy(selected), min(energy(y) for y in product((0, 1), repeat=4)), places=7)
                self.assertEqual(selected[3], sample[3] > .5)
                if not strength:
                    np.testing.assert_array_equal(selected, sample > .5)

        contrast = BaseGraph(2, np.array([0]), np.array([1]), np.array([1.], np.float32))
        fixed = min_cut(contrast, [.8, .2], strength=1.5, query_modulation=False)
        modulated = min_cut(contrast, [.8, .2], strength=1.5, query_modulation=True)
        self.assertEqual(fixed[0], fixed[1])
        np.testing.assert_array_equal(modulated, [True, False])

    def test_scannet_counts_opacity_and_class_mean(self):
        labels = torch.tensor([1, 1, 1, 2, 2, 8, 36])
        opacity = torch.tensor([1., 1, 1, .1, .09, 1, 1])
        ids = torch.tensor([0, 1, 3, 4, 5, 6])
        text = torch.eye(19)
        lookup = {i: idx for idx, i in enumerate(CLASS_SETS[19])}
        features = text[[lookup[i] for i in (1, 1, 1, 2, 8, 36)]]
        scored = protocol_scores(features, ids, labels, opacity, text)
        self.assertEqual(set(scored), {"19", "15", "10"})
        self.assertEqual(scored["19"]["total"][:2], [3, 1])
        self.assertEqual(scored["19"]["abstentions"], 1)
        self.assertEqual(scored["19"]["intersection"][:2], [2, 0])
        self.assertEqual(scored["19"]["union"][:2], [4, 1])
        self.assertAlmostEqual(scored["19"]["mAcc"], 2/3, places=6)
        self.assertAlmostEqual(scored["19"]["overall_accuracy"], 4/6, places=6)
        self.assertNotEqual(scored["10"]["mAcc"], scored["10"]["overall_accuracy"])

    def test_registers_are_present_and_excluded_from_patch_grid(self):
        from dinov2.models.vision_transformer import DinoVisionTransformer

        model = DinoVisionTransformer(img_size=28, patch_size=14, embed_dim=24,
                                      depth=1, num_heads=3, num_register_tokens=4,
                                      interpolate_antialias=True, interpolate_offset=0.).eval()
        image = torch.zeros((1, 3, 28, 42))
        with torch.no_grad():
            prepared = model.prepare_tokens_with_masks(image)
            self.assertEqual(tuple(prepared.shape), (1, 11, 24))
            torch.testing.assert_close(prepared[:, 1:5], model.register_tokens)
            patches, cls = model.get_intermediate_layers(image, reshape=True, return_class_token=True)[0]
            self.assertEqual(tuple(patches.shape), (1, 24, 2, 3))
            self.assertEqual(tuple(cls.shape), (1, 24))

    def test_ablations_route_to_independent_switches(self):
        from argparse import Namespace
        from pathlib import Path
        import yaml
        from script.dara_paper import CASES, apply_case, choose_method, configured_case
        from utils.dara_paper import gate_settings

        identities = set()
        for case, (prop, ray, proj, method) in CASES.items():
            config = yaml.safe_load(Path("configs/dara_paper.yaml").read_text())
            args = Namespace(case=case, propagation=None, ray_gate=None, projection_gate=None,
                             selection_method=None)
            apply_case(config, args)
            self.assertEqual(configured_case(config), (prop, ray, proj))
            self.assertEqual(choose_method({"config": config}, args), method)
            gate = gate_settings(config)
            self.assertEqual((gate["ray_gate"], gate["core_gate"]), (ray, proj))
            self.assertEqual((gate["ray_threshold"], gate["ray_absolute"], gate["core_coverage"]),
                             (.2, .01, .8))
            identities.add((gate["experiment_name"], prop))
        self.assertEqual(len(identities), 6)
        args.case = 1
        with self.assertRaises(ValueError):
            choose_method({"config": config}, args)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class PaperCUDA(unittest.TestCase):
    def test_real_rasterizer_separates_relevance_and_3d_selection(self):
        from script.dara_paper import render_rgb, render_values
        from tests.test_dara_gate import CUDAContract
        from utils.dara_gate import uplifting_strict

        fixture = CUDAContract()
        fixture.setUpClass()
        gaussian, camera, pixels, _ = fixture.fixture()
        n = len(gaussian._xyz)
        gaussian._features_dc = torch.zeros(n, 1, 3, device="cuda")
        gaussian._features_rest = torch.empty(n, 0, 3, device="cuda")
        image = render_rgb(gaussian, camera)
        features, ids, audit = uplifting_strict([(torch.from_numpy(pixels), camera)], gaussian,
                                               ray_threshold=.2, ray_absolute=.01, core_coverage=.8,
                                               gaussian_count_threshold=400000)
        self.assertEqual((len(ids), audit["semantic_gaussians"]), (n, n))
        graph = build_base_graph(gaussian._xyz, features, k=2)
        propagated = propagate_clip(features, graph)
        torch.testing.assert_close(propagated.cpu(), propagate_clip(features.cpu(), graph), atol=1e-6, rtol=1e-6)
        relevance = query_relevance(propagated, torch.tensor([[1., 1., 0.]], device="cuda"),
                                    torch.tensor([[0., 1., 1.]], device="cuda").repeat(4, 1))
        selection = ids[torch.from_numpy(min_cut(graph, relevance[0].cpu().numpy(), strength=0)).cuda()]
        continuous = render_values(gaussian, camera, ids, relevance)
        silhouette = render_values(gaussian, camera, selection)
        self.assertEqual(continuous.shape, (1, 9, 9))
        self.assertEqual(silhouette.shape, (9, 9))
        self.assertTrue(torch.isfinite(continuous).all() and torch.isfinite(silhouette).all())
        self.assertTrue(torch.equal(image, render_rgb(gaussian, camera)))


if __name__ == "__main__":
    unittest.main()
