"""CPU-only validation for reviewer 2 comparison, bootstrap and removal tools."""
from argparse import Namespace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from diffusion.dara_cut import CUT_MODES, min_cut
from diffusion.dara_graph import BaseGraph
from script.dara_bootstrap import compare, paired_bootstrap, write_outputs
from script.dara_removal_metrics import evaluate, score_view, summarize


def bootstrap_fixture(root, dataset):
    reference, candidate = [], []
    for index in range(3):
        for method, results in (("reference", reference), ("candidate", candidate)):
            value = int(method == "candidate")
            data = dict(kind="synthetic", dataset=dataset, scene=f"synthetic_{index}",
                        config=dict(models={}, evaluation=dict(sam_repetitions=3)),
                        runtime_sources=dict(sha256={"fixture": "synthetic"}), source_sha256=f"synthetic_{index}")
            if dataset == "lerf":
                data.update(task="2d", gt_protocol="synthetic polygons", views=["test"],
                            annotation_files={"test.json": f"synthetic_{index}"}, samples=[
                                dict(scene=data["scene"], view="test", query="target", repeat=0,
                                     intersection=index + value, union=4, iou=(index + value)/4)])
            else:
                confusion = np.zeros((11, 11), dtype=np.int64)
                confusion[1, 1] = index + value + 1
                confusion[1, 2] = 4 - confusion[1, 1]
                confusion[2, 2] = 2
                inter = confusion.diagonal()[1:]
                total = confusion.sum(axis=1)[1:]
                union = total + confusion.sum(axis=0)[1:] - inter
                data.update(task="scannet", gt_xyz_order_exact=True, gt_sha256=f"gt_{index}",
                            protocols={"10": dict(label_ids=list(range(1, 11)),
                                                   confusion_matrix=confusion.tolist(), intersection=inter.tolist(),
                                                   correct=inter.tolist(), total=total.tolist(), union=union.tolist())})
            path = root / f"{dataset}_{method}_{index}.json"
            path.write_text(json.dumps(data))
            results.append(path)
    return Namespace(dataset=dataset, metric="miou", reference=reference, candidate=candidate,
                     kind="synthetic", scannet_classes=10, pool_samples=False, draws=10000, seed=42,
                     reference_name="A_baseline", candidate_name="B_variant")


def removal_fixture(root):
    before = np.zeros((2, 2, 3), dtype=np.uint8)
    after = before.copy()
    after[0] = 255
    after[1, 0, 0] = 255
    files = dict(before=before, after=after, target_gt_mask=np.array([[1, 1], [0, 0]], dtype=np.uint8),
                 selection_projection_mask=np.array([[255, 0], [255, 0]], dtype=np.uint8))
    for key, image in files.items():
        Image.fromarray(image).save(root / f"{key}.png")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(dict(kind="synthetic", gt_provenance="Independent artificial test mask",
        views=[dict(scene="synthetic", view="example", **{key: f"{key}.png" for key in files})])))
    return manifest


class MatchedCutCPU(unittest.TestCase):
    def test_all_modes_match_exhaustive_energy_and_actual_capacity_budgets(self):
        graph = BaseGraph(4, np.array([0, 0, 1]), np.array([1, 2, 2]),
                          np.array([.3, .8, .6], dtype=np.float32))
        for p, strength in product(([.04, .7, .26, .5], [.8, .2, .77, .98], [.5]*4,
                                    [0., 1., .5, .21]), (0., .2, 4.)):
            p = np.asarray(p)
            base = graph.affinity.astype(np.float64)
            modulated = base * np.exp(-np.square(p[graph.u] - p[graph.v]))
            pairwise = dict(fixed_gc=strength * base, qsg_cut=strength * modulated,
                            rm_fixed_gc=strength * (modulated.sum() / base.sum()) * base)
            clipped = np.clip(p, 1e-8, 1-1e-8)
            budgets = {}
            for mode, capacity in pairwise.items():
                selected, stats = min_cut(graph, p, strength, mode=mode, return_stats=True)

                def energy(labels):
                    y = np.asarray(labels, dtype=bool)
                    return -np.log(np.where(y, clipped, 1-clipped)).sum() + capacity[y[graph.u] != y[graph.v]].sum()

                self.assertAlmostEqual(energy(selected), min(energy(y) for y in product([0, 1], repeat=4)))
                self.assertAlmostEqual(stats["total_pairwise_capacity"], capacity.sum())
                budgets[mode] = stats["total_pairwise_capacity"]
            self.assertAlmostEqual(budgets["rm_fixed_gc"], budgets["qsg_cut"])

    def test_empty_and_zero_base_graphs_reduce_to_unaries(self):
        empty = np.empty(0, dtype=np.int32)
        fixtures = [(BaseGraph(n, empty, empty, empty.astype(np.float32)), [.23, .8][:n]) for n in (0, 2)]
        fixtures.append((BaseGraph(2, np.array([0]), np.array([1]), np.array([0.])), [.23, .8]))
        for graph, p in fixtures:
            for mode in CUT_MODES:
                selected, stats = min_cut(graph, p, mode=mode, return_stats=True)
                np.testing.assert_array_equal(selected, np.asarray(p) > .5)
                self.assertEqual(stats["total_pairwise_capacity"], 0)
                self.assertEqual(stats["rho_q"], 0)
                self.assertEqual(stats["lambda_match_q"], 0)


class BootstrapCPU(unittest.TestCase):
    def test_shared_draws_reproduce_direct_paired_resampling(self):
        seed = 11
        draws = 10000
        a, b, weights = np.array([20., 60., 15.]), np.array([30., 52., 21.]), np.array([3, 5, 2])
        actual = paired_bootstrap(a, b, weights, draws, seed)
        sampled = np.random.default_rng(seed).integers(3, size=(draws, 3))
        direct = np.average((b - a)[sampled], axis=1, weights=weights[sampled])
        delta = actual["candidate_minus_reference"]
        np.testing.assert_allclose([delta["bootstrap_mean"], delta["bootstrap_std"],
                                    delta["ci95_low"], delta["ci95_high"]],
                                   [direct.mean(), direct.std(ddof=1), *np.quantile(direct, [.025, .975])])
        self.assertEqual(actual, paired_bootstrap(a, b, weights, draws, seed))

    def test_lerf_and_scannet_outputs_and_reject_mixed_code(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset in ("lerf", "scannet"):
                args = bootstrap_fixture(root, dataset)
                result = compare(args)
                self.assertEqual(result["kind"], "synthetic")
                self.assertEqual(len(result["per_scene"]), 3)
                self.assertEqual(result["draws"], 10000)
                out = root / dataset
                write_outputs(result, out)
                self.assertEqual(set(x.name for x in out.iterdir()),
                                 {"bootstrap.json", "bootstrap.csv", "bootstrap.tex"})
                self.assertIn("A" + chr(92) + "_baseline", (out/"bootstrap.tex").read_text())
                changed = args.candidate[-1]
                data = json.loads(changed.read_text())
                data["runtime_sources"]["sha256"]["fixture"] = "different"
                changed.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "different versions"):
                    compare(args)

    def test_constant_paired_difference_and_single_scene_rejection(self):
        bounds = paired_bootstrap([1, 2, 3], [3, 4, 5])["candidate_minus_reference"]
        self.assertEqual((bounds["estimate"], bounds["ci95_low"], bounds["ci95_high"]), (2, 2, 2))
        with self.assertRaisesRegex(ValueError, "at least two"):
            paired_bootstrap([1], [2])


class RemovalCPU(unittest.TestCase):
    def test_real_image_io_uses_non_target_gt_complement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = removal_fixture(root)
            result = evaluate(manifest)
            row = result["views"][0]
            self.assertEqual(row["tc"], .5)
            self.assertAlmostEqual(row["nt_mae"], 1/6)
            self.assertEqual(row["selection_pixels"], 2)
            self.assertEqual(row["non_target_abs_rgb_error"], 1)
            self.assertEqual(result["scene_summaries"]["synthetic"]["tc_pooled"], .5)
            invalid = json.loads(manifest.read_text())
            invalid["views"][0]["selection_projection_mask"] = invalid["views"][0]["target_gt_mask"]
            manifest.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "independent"):
                evaluate(manifest)

    def test_missing_regions_and_pixel_pooling(self):
        before = np.zeros((1, 2, 3))
        after = np.ones_like(before)
        none, all_pixels = np.zeros((1, 2), dtype=bool), np.ones((1, 2), dtype=bool)
        a, b = score_view(before, after, none, none), score_view(before, after, all_pixels, all_pixels)
        self.assertIsNone(a["tc"])
        self.assertEqual(a["nt_mae"], 1)
        self.assertEqual(b["tc"], 1)
        self.assertIsNone(b["nt_mae"])
        summary = summarize([a, b])
        self.assertEqual(summary["tc_defined_views"], 1)
        self.assertEqual(summary["nt_mae_defined_views"], 1)
        self.assertEqual(summary["nt_mae_pooled"], 1)
        with self.assertRaisesRegex(ValueError, "aligned"):
            score_view(before, after[:, :1], none, all_pixels)


if __name__ == "__main__":
    unittest.main()
