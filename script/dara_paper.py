"""Prepare reusable DARA paper features, evaluate benchmarks, or export a 3D selection."""
import argparse
import json
from itertools import combinations
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from diffusion.dara_cut import CUT_MODES, LERF_SCALE, REFERENCE_TEXTS, min_cut, query_relevance
from utils.dara_artifacts import file_hash, local_extension_info, runtime_sources
from utils.dara_paper import (
    load_features, load_scene, native_resolution, prepare, profile_end, profile_start, scene_source,
)

# Propagation, ray gate, projection gate, 3D selection.
CASES = {
    1: (False, False, False, "threshold"),
    2: (True, False, False, "threshold"),
    3: (True, True, False, "threshold"),
    4: (True, False, True, "threshold"),
    5: (True, True, True, "threshold"),
    6: (False, True, True, "threshold"),
    7: (True, True, True, "fixed_gc"),
    8: (True, False, False, "qsg_cut"),
    9: (True, True, True, "qsg_cut"),
}
SELECTIONS = ("threshold", *CUT_MODES)


def configured_case(config):
    gate = config["dara_gate"]
    return (config["feature_propagation"]["enabled"],
            gate["enable_ray_gate"], gate["enable_projection_gate"])


def apply_case(config, args):
    flags = CASES[args.case][:3] if args.case else configured_case(config)
    config["feature_propagation"]["enabled"] = flags[0] if args.propagation is None else args.propagation
    gate = config["dara_gate"]
    gate["enable_ray_gate"] = flags[1] if args.ray_gate is None else args.ray_gate
    gate["enable_projection_gate"] = flags[2] if args.projection_gate is None else args.projection_gate


def choose_method(meta, args):
    config = meta["config"]
    if args.case and configured_case(config) != CASES[args.case][:3]:
        raise ValueError("The bundle gate/propagation settings do not match the requested case")
    if args.case and args.selection_method and args.selection_method != CASES[args.case][3]:
        raise ValueError("The selection method disagrees with the requested case")
    return (args.selection_method or (CASES[args.case][3] if args.case else
            "qsg_cut" if config["qsg_cut"]["query_modulation"] else "fixed_gc"))


def clip_encoder(meta, device="cuda"):
    from clip_utils.openclip_encoder import OpenCLIPNetwork

    feature = meta["inputs"]["feature_inputs"][1]
    checkpoint = feature["feature"]["clip_ckpt"]
    if file_hash(checkpoint) != feature["input_files"][str(Path(checkpoint).resolve())]:
        raise ValueError("OpenCLIP checkpoint differs from the image feature checkpoint")
    return OpenCLIPNetwork(device, checkpoint_path=checkpoint)


def text_relevance(meta, features, prompts):
    config = meta["config"]["qsg_cut"]
    if tuple(config["reference_texts"]) != REFERENCE_TEXTS:
        raise ValueError("The paper uses four fixed OpenCLIP references in the configured order")
    model = clip_encoder(meta, features.device)
    model.set_positives(prompts)
    return query_relevance(features, model.pos_embeds, model.neg_embeds)


def select_ids(meta, graph, ids, relevance, method, edge_stats=None):
    from skimage.filters import threshold_otsu

    if method == "threshold":
        # LUDVIG 3D binarization with Otsu on positive relevance and cutoff=0.
        values = relevance[relevance > 0]
        return ids[relevance > float(threshold_otsu(values.cpu().numpy()))] if len(values) else ids[:0]
    result = min_cut(graph, relevance.cpu().numpy(), strength=meta["config"]["qsg_cut"]["lambda"],
                     mode=method, return_stats=edge_stats is not None)
    if edge_stats is not None:
        mask, stats = result
        edge_stats.update(stats)
    else:
        mask = result
    return ids[torch.from_numpy(mask).to(ids.device)]


def render_values(gaussians, camera, ids, values=None):
    from gaussiansplatting.gaussian_renderer import camera2rasterizer

    device = gaussians._xyz.device
    rasterizer = camera2rasterizer(camera, torch.zeros(3, device=device))
    if values is None:
        if not len(ids):
            return torch.zeros((camera.image_height, camera.image_width), device=device)
        xyz, opacity = gaussians._xyz[ids], gaussians.get_opacity[ids]
        scale, rotation = gaussians.get_scaling[ids], gaussians.get_rotation[ids]
        colors = torch.ones((len(ids), 3), device=device)
    else:
        xyz, opacity = gaussians._xyz, gaussians.get_opacity
        scale, rotation = gaussians.get_scaling, gaussians.get_rotation
        colors = torch.zeros((len(xyz), 3), device=device)
        colors[ids, :len(values)] = values.T
    image, _, _ = rasterizer(
        means3D=xyz, means2D=torch.zeros_like(xyz), opacities=opacity,
        colors_precomp=colors, scales=scale, rotations=rotation,
    )
    return image[0] if values is None else image[:len(values)]


def threshold_mask(relevance, config, sam=None):
    from skimage import filters

    if not torch.any(relevance > 0):
        return np.zeros(relevance.shape, dtype=bool)
    eligible = relevance[relevance / relevance.max() > config["mask_cutoff"]]
    if not len(eligible):
        return np.zeros(relevance.shape, dtype=bool)
    method = config["mask_threshold_method"]
    fn = {"otsu": filters.threshold_otsu, "li": filters.threshold_li, "yen": filters.threshold_yen}[method]
    threshold = fn(eligible.cpu().numpy())
    if sam is None:
        return (relevance > threshold).cpu().numpy()
    from utils.sam import sam_predict

    q = 1 - (relevance > threshold).float().mean()
    prompts = relevance >= torch.quantile(relevance, q)
    return sam_predict(sam, [prompts], npo=3, npr=20, multimask_output=False,
                       return_mask=method).reshape(relevance.shape) > 0


def evaluate_lerf(args, meta, ids, clip, graph, gaussians, root):
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_pil_image

    from clip_utils.lerf import is_in_box, load_gt_lerfdata
    from utils.dara_cameras import load_cameras
    from utils.dara_experiments import evaluation_names
    from utils.image import image_from_path

    scene = meta["inputs"]["scene"]
    eval_config = meta["config"]["evaluation"]
    annotations = Path(eval_config["lerf_annotations"]) / scene
    gt, _ = load_gt_lerfdata(annotations)
    views = evaluation_names(gt, args.eval_views, 1 if args.smoke and not args.eval_views else None)
    h, w = native_resolution("lerf", scene, root, meta["config"])
    cameras = load_cameras(root, h, w, names=views)
    if args.opengaussian_gt:
        from PIL import Image

        files = {}
        for view in views:
            masks = {}
            for path in sorted((Path(args.opengaussian_gt) / view).glob("*.jpg")):
                mask = np.asarray(Image.open(path).convert("L")) > 10
                if mask.shape != (h, w):
                    raise ValueError(f"Unexpected OpenGaussian GT mask size in {path}")
                masks[path.stem] = {"mask": mask}
                files[f"{view}/{path.name}"] = file_hash(path)
            if not masks:
                raise ValueError(f"No OpenGaussian ground-truth masks for {view}")
            gt[view] = masks
    else:
        files = {p.name: file_hash(p) for p in annotations.glob("frame_*.json")}
    prompts = sorted({prompt for view in views for prompt in gt[view]})
    relevance = text_relevance(meta, clip, prompts)
    scores = dict(zip(prompts, relevance))
    sam = None
    repeats = 1
    if args.sam:
        from utils.sam import load_sam1
        sam = load_sam1(meta["config"]["models"]["sam_ckpt"])
        repeats = eval_config["sam_repetitions"]
        if repeats < 1:
            raise ValueError("SAM repetition count must be positive")
    selection = {}
    method = choose_method(meta, args) if args.task == "3d" else None
    pairwise = {}
    if method:
        selection = {q: select_ids(meta, graph, ids, scores[q], method,
                                   pairwise.setdefault(q, {}) if method in CUT_MODES else None)
                     for q in prompts}
    rows = []
    rgb_before = render_rgb(gaussians, cameras[0])
    smooth = eval_config["localization_smooth"] if args.task == "localization" else None
    for cam in cameras:
        view = cam.image_name
        if sam:
            image = image_from_path(str(root / "images"), view, resize_down=None)
            if image.shape[-2:] != (h, w):
                image = F.interpolate(image[None], size=(h, w), mode="bilinear", align_corners=False)[0]
            sam.set_image(np.asarray(to_pil_image(image.cpu())))
        queries = list(gt[view])
        for start in range(0, len(queries), 3):
            group = queries[start:start + 3]
            maps = (None if method else render_values(gaussians, cam, ids,
                    torch.stack([scores[q] for q in group])))
            for pos, q in enumerate(group):
                annotation = gt[view][q]
                rendered = render_values(gaussians, cam, selection[q]) if method else maps[pos]
                if not torch.isfinite(rendered).all():
                    raise ValueError(f"Nonfinite rendering for {view}, {q}")
                sample = dict(scene=scene, view=view, query=q)
                if args.task == "localization":
                    if smooth:
                        kernel = rendered.new_ones((1, 1, smooth, smooth)) / (smooth**2)
                        rendered = F.conv2d(rendered[None, None], kernel, padding="same")[0, 0]
                    peak = torch.argwhere(rendered == rendered.max()).cpu().numpy()[:, ::-1] if rendered.max() > 0 else []
                    rows.append(dict(sample, correct=is_in_box(peak, annotation["bboxes"])))
                    continue
                truth = annotation["mask"].astype(bool)
                for repeat in range(repeats):
                    mask = ((rendered > eval_config["silhouette_threshold"]).cpu().numpy() if method else
                            threshold_mask(rendered, eval_config, sam))
                    intersection = int(np.count_nonzero(truth & mask))
                    union = int(np.count_nonzero(truth | mask))
                    rows.append(dict(sample, repeat=repeat, intersection=intersection,
                                     union=union, iou=intersection / union if union else 0.))
    if not torch.equal(rgb_before, render_rgb(gaussians, cameras[0])):
        raise AssertionError("Original RGB render changed")
    result = dict(samples=rows, views=views, prompts=prompts, selection_method=method,
                  sam_enabled=args.sam, rgb_bitwise_unchanged=True, gamma=LERF_SCALE,
                  pairwise_by_query=pairwise,
                  annotation_files=files,
                  gt_protocol="OpenGaussian JPEG masks" if args.opengaussian_gt else "LERF-OVS LabelMe polygons")
    if sam:
        result["sam_checkpoint_sha256"] = file_hash(meta["config"]["models"]["sam_ckpt"])
    if args.task == "localization":
        result["localization_accuracy"] = 100 * float(np.mean([r["correct"] for r in rows]))
    else:
        ious = np.asarray([r["iou"] for r in rows])
        result.update(miou=100 * float(ious.mean()), acc_at_025=100 * float((ious > .25).mean()))
    return result, selection


def render_rgb(gaussians, camera, indices=slice(None)):
    from gaussiansplatting.gaussian_renderer import camera2rasterizer

    rasterizer = camera2rasterizer(camera, gaussians._xyz.new_zeros(3), gaussians.active_sh_degree)
    xyz = gaussians._xyz[indices]
    if not len(xyz):
        return xyz.new_zeros(3, camera.image_height, camera.image_width)
    image, _, _ = rasterizer(
        means3D=xyz, means2D=torch.zeros_like(xyz),
        opacities=gaussians.get_opacity[indices], shs=gaussians.get_features[indices],
        scales=gaussians.get_scaling[indices], rotations=gaussians.get_rotation[indices],
    )
    return image


def evaluate_scannet(meta, ids, features, gaussians, root):
    from plyfile import PlyData
    from utils.dara_scannet import CLASS_SETS, protocol_scores, validate_gt_alignment
    from script.eval_scannet import nyu40_dict

    scene = meta["inputs"]["scene"]
    gt_path = root / f"{scene}_vh_clean_2.labels.ply"
    gt = PlyData.read(gt_path)["vertex"]
    xyz = np.stack([gt[k] for k in ("x", "y", "z")], axis=1)
    validate_gt_alignment(gaussians._xyz.cpu().numpy(), xyz)
    labels = torch.as_tensor(np.asarray(gt["label"]).astype(np.int64), device=features.device)
    config = meta["config"]["evaluation"]
    names = [nyu40_dict[i] for i in CLASS_SETS[19]]
    text_path = None
    if config["scannet_clip_source"] == "opengaussian":
        text_path = Path(config["scannet_text_features"])
        text = json.loads(text_path.read_text())
        embeddings = torch.tensor([text[name] for name in names], device=features.device)
    else:
        embeddings = clip_encoder(meta).encode_text(names, features.device)
    scores = protocol_scores(features, ids, labels, gaussians.get_opacity.reshape(-1), embeddings)
    return dict(protocols=scores, gt_sha256=file_hash(gt_path), gt_xyz_order_exact=True,
                text_features_sha256=file_hash(text_path) if text_path else None)


@torch.no_grad()
def downstream(args):
    local_extension_info()
    start = profile_start()
    manifest = json.loads((Path(args.bundle) / "manifest.json").read_text())
    dataset = manifest["inputs"]["dataset"]
    task = args.task if args.command == "evaluate" else "3d"
    if (task == "scannet") != (dataset == "scannet"):
        raise ValueError("Use the ScanNet task for ScanNet bundles and LERF tasks for LERF bundles")
    if args.command == "evaluate" and args.sam and task != "2d":
        raise ValueError("SAM is only available for LERF 2D segmentation")
    if task != "3d" and (args.case or args.selection_method or getattr(args, "opengaussian_gt", None)):
        raise ValueError("Selection options and OpenGaussian masks only apply to the 3D task")
    if task == "scannet" and args.eval_views:
        raise ValueError("ScanNet scores all valid GT vertices")
    method = choose_method(manifest, args) if task == "3d" else None
    meta, ids, clip, graph = load_features(args.bundle, with_graph=method in CUT_MODES)
    if args.command == "select":
        relevance = text_relevance(meta, clip, [args.query])[0]
        edge_stats = {}
        selection = {args.query: select_ids(meta, graph, ids, relevance, method,
                                          edge_stats if method in CUT_MODES else None)}
        result = dict(selection_method=method, query=args.query, pairwise=edge_stats,
                      selected_gaussians=len(selection[args.query]), gamma=LERF_SCALE)
    else:
        root, ply = scene_source(dataset, meta["inputs"]["scene"])
        if file_hash(ply) != meta["inputs"]["source_sha256"]:
            raise ValueError("Bundle source differs from the original 3DGS reconstruction")
        gaussians = load_scene(ply)
        selection = {}
        if task == "scannet":
            result = evaluate_scannet(meta, ids, clip, gaussians, root)
        else:
            result, selection = evaluate_lerf(args, meta, ids, clip, graph, gaussians, root)
    result.update(schema="dara_paper_metrics_v1", task="select" if args.command == "select" else task, case=args.case,
                  feature_provenance=dict(bundle_schema=meta["schema"], sources=meta["inputs"]["sources"],
                                          extension=meta["inputs"]["extension"],
                                          extractor_sources=[item["extractor_sources"]
                                                             for item in meta["inputs"]["feature_inputs"]]),
                  scope=dict(reference=meta.get("reference_scope", "unknown"),
                             evaluation="subset" if (getattr(args, "smoke", False) or
                                                      getattr(args, "eval_views", None)) else "all"),
                  dataset=dataset, scene=meta["inputs"]["scene"],
                  smoke=bool(meta["inputs"]["smoke"] or getattr(args, "smoke", False) or
                             getattr(args, "eval_views", None)),
                  feature_identity=meta["identity"], config=meta["config"],
                  source_sha256=meta["inputs"]["source_sha256"],
                  original_gaussians=meta["original_gaussians"], semantic_gaussians=len(ids),
                  profile=profile_end(start), runtime_sources=runtime_sources(
                      ["script/dara_paper.py", "diffusion/dara_cut.py", "utils/dara_scannet.py",
                       "utils/sam.py", "clip_utils/lerf.py", "clip_utils/openclip_encoder.py"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    if selection:
        result["selected_original_ids"] = {}
        for index, (query, selected) in enumerate(selection.items()):
            name = "target_indices.npy" if args.command == "select" else f"selected_{index:04d}.npy"
            np.save(out / name, selected.cpu().numpy())
            result["selected_original_ids"][query] = name
        if args.command == "select":
            (out / "metadata.json").write_text(json.dumps({
                "original_gs_source": meta["source_ply"],
                "source_sha256": meta["inputs"]["source_sha256"],
                "query": args.query,
            }, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {out / 'metrics.json'}", flush=True)


@torch.no_grad()
def compare_cuts_cpu(args):
    """Compare all cut controls on one immutable feature, graph and relevance cache."""
    meta, ids, clip, graph = load_features(args.bundle, with_graph=True, device="cpu")
    if meta["inputs"]["dataset"] != "lerf":
        raise ValueError("Arbitrary paper text queries require a LERF OpenCLIP bundle")
    if args.relevance:
        with np.load(args.relevance, allow_pickle=False) as cache:
            if cache["feature_identity"].item() != meta["identity"]:
                raise ValueError("Cached relevance belongs to another feature bundle")
            prompts, values = cache["queries"].tolist(), cache["relevance"]
        source = dict(kind="reused_relevance", path=str(Path(args.relevance).resolve()),
                      sha256=file_hash(args.relevance))
    else:
        prompts = args.queries
        values = text_relevance(meta, clip, prompts).numpy()
        source = dict(kind="same_checkpoint_cpu_text_encoding", precision="fp32", gamma=LERF_SCALE,
                      reference_texts=list(REFERENCE_TEXTS),
                      clip_checkpoint=meta["inputs"]["feature_inputs"][1]["feature"]["clip_ckpt"])
    if (not prompts or any(not isinstance(q, str) or not q.strip() for q in prompts)
            or len(prompts) != len(set(prompts)) or values.shape != (len(prompts), len(ids))):
        raise ValueError("Expected nonempty unique text queries and an aligned relevance matrix")

    selections, difference_ids, comparisons = {}, {}, []
    for index, (query, relevance) in enumerate(zip(prompts, torch.from_numpy(values))):
        selected, pairwise = {}, {}
        for mode in CUT_MODES:
            selected[mode] = select_ids(meta, graph, ids, relevance, mode, pairwise.setdefault(mode, {})).numpy()
            selections[f"query_{index:04d}_{mode}"] = selected[mode]
        rm = pairwise["rm_fixed_gc"]["total_pairwise_capacity"]
        qsg = pairwise["qsg_cut"]["total_pairwise_capacity"]
        if not math.isclose(rm, qsg, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError("RM-Fixed GC and QSG-Cut capacity budgets differ")
        differences = {}
        for left, right in combinations(CUT_MODES, 2):
            left_only = np.setdiff1d(selected[left], selected[right], assume_unique=True)
            right_only = np.setdiff1d(selected[right], selected[left], assume_unique=True)
            key = f"query_{index:04d}_{left}__{right}"
            id_keys = dict(only_left=key + "_only_left", only_right=key + "_only_right")
            difference_ids[id_keys["only_left"]] = left_only
            difference_ids[id_keys["only_right"]] = right_only
            differences[f"{left}__{right}"] = dict(intersection=selected[left].size - left_only.size,
                                                   only_left=left_only.size, only_right=right_only.size,
                                                   symmetric_difference=left_only.size + right_only.size,
                                                   id_keys=id_keys)
        comparisons.append(dict(query=query, selected_counts={k: len(v) for k, v in selected.items()},
                                pairwise=pairwise, differences=differences,
                                selection_keys={mode: f"query_{index:04d}_{mode}" for mode in CUT_MODES},
                                rm_qsg_budget_abs_difference=abs(rm - qsg)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "selected_original_ids.npz", **selections)
    np.savez_compressed(out / "selection_difference_ids.npz", **difference_ids)
    np.savez_compressed(out / "relevance.npz", queries=np.asarray(prompts), relevance=values,
                        feature_identity=np.asarray(meta["identity"]))
    result = dict(schema="dara_cpu_cut_comparison_v1", kind="smoke_diagnostic" if meta["inputs"]["smoke"]
                  else "selection_only", scene=meta["inputs"]["scene"], device="cpu",
                  feature_identity=meta["identity"], source_ply_sha256=meta["inputs"]["source_sha256"],
                  bundle=str(Path(args.bundle).resolve()), original_gaussians=meta["original_gaussians"],
                  semantic_gaussians=len(ids), undirected_edges=len(graph.u),
                  bundle_artifacts=meta["artifacts"], relevance_source=source, comparisons=comparisons,
                  runtime_sources=runtime_sources(["script/dara_paper.py", "diffusion/dara_cut.py",
                                                   "clip_utils/openclip_encoder.py"]))
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote CPU cut comparison to {out}")


@torch.no_grad()
def render_removal_inputs(args):
    """Export lossless aligned renders and independent LabelMe GT for R2.8."""
    from PIL import Image
    from clip_utils.lerf import load_gt_lerfdata
    from utils.dara_cameras import load_cameras
    from utils.dara_semantics import validate_indices

    selection = Path(args.selection)
    meta = json.loads((selection / "metrics.json").read_text())
    if meta["task"] != "select" or meta["dataset"] != "lerf":
        raise ValueError("Expected a LERF single-query paper selection")
    scene, query = meta["scene"], meta["query"]
    root, ply = scene_source("lerf", scene)
    if file_hash(ply) != meta["source_sha256"]:
        raise ValueError("Selection belongs to another 3DGS source")
    config = meta["config"]
    annotations = Path(config["evaluation"]["lerf_annotations"]) / scene
    gt, _ = load_gt_lerfdata(annotations)
    views = [view for view, objects in gt.items() if query in objects]
    if not views:
        raise ValueError(f"No independent LabelMe mask for {query!r} in {scene}")
    h, w = native_resolution("lerf", scene, root, config)
    indices = torch.from_numpy(np.load(selection / meta["selected_original_ids"][query], allow_pickle=False))
    validate_indices(indices, meta["original_gaussians"])
    local_extension_info()
    start = profile_start()
    gaussians = load_scene(ply)
    if len(gaussians._xyz) != meta["original_gaussians"]:
        raise ValueError("Selection and source Gaussian count differ")
    indices = indices.to(gaussians._xyz.device)
    retained = torch.ones(len(gaussians._xyz), device=indices.device, dtype=torch.bool)
    retained[indices] = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for camera in load_cameras(root, h, w, names=views):
        view = camera.image_name
        silhouette = render_values(gaussians, camera, indices)
        before = render_rgb(gaussians, camera)
        after = render_rgb(gaussians, camera, retained)
        if not all(torch.isfinite(values).all() for values in (silhouette, before, after)):
            raise ValueError(f"Nonfinite removal render for {view}")
        frames = dict(
            before=before.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy(),
            after=after.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy(),
            selection_projection_mask=(silhouette > config["evaluation"]["silhouette_threshold"]).byte().cpu().numpy() * 255,
            target_gt_mask=gt[view][query]["mask"].astype(bool).astype(np.uint8) * 255,
        )
        row = dict(scene=scene, view=view)
        for key, values in frames.items():
            name = f"{view}_{key}.png"
            Image.fromarray(values).save(out / name)
            row[key] = name
        rows.append(row)
    diagnostic = meta["smoke"] or meta.get("scope", {}).get("reference") != "all"
    result = dict(kind="diagnostic" if diagnostic else "real", views=rows, query=query,
                  gt_provenance=f"Independent LERF-OVS LabelMe polygons in {annotations.resolve()}",
                  annotation_sha256={p.name: file_hash(p) for p in sorted(annotations.glob("frame_*.json"))},
                  selection_method=meta["selection_method"], feature_identity=meta["feature_identity"],
                  source_ply_sha256=meta["source_sha256"], selected_gaussians=len(indices),
                  projection_threshold=config["evaluation"]["silhouette_threshold"],
                  runtime=profile_end(start))
    (out / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--dataset", required=True, choices=("lerf", "scannet"))
    build.add_argument("--scene", required=True)
    build.add_argument("--config", default="configs/dara_paper.yaml")
    build.add_argument("--uplift-views", nargs="+")
    build.add_argument("--smoke", action="store_true")
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--smoke-dino-cpu", action="store_true", help="Run only DINO inference on CPU for a smoke test")
    for flag in ("ray-gate", "projection-gate", "propagation"):
        build.add_argument("--" + flag, action=argparse.BooleanOptionalAction)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--task", required=True, choices=("localization", "2d", "3d", "scannet"))
    evaluate.add_argument("--sam", action="store_true")
    evaluate.add_argument("--smoke", action="store_true")
    evaluate.add_argument("--eval-views", nargs="+")
    evaluate.add_argument("--opengaussian-gt", help="Directory containing per-frame OpenGaussian 3D GT masks")
    select = commands.add_parser("select")
    select.add_argument("--query", required=True)
    removal = commands.add_parser("render-removal-inputs")
    removal.add_argument("--selection", required=True, help="Output directory of the paper select command")
    removal.add_argument("--out", required=True)
    compare = commands.add_parser("compare-cuts-cpu")
    compare.add_argument("--bundle", required=True)
    compare.add_argument("--out", required=True)
    query_source = compare.add_mutually_exclusive_group(required=True)
    query_source.add_argument("--queries", nargs="+")
    query_source.add_argument("--relevance", help="Reuse relevance.npz from a CPU comparison of this bundle")
    for command in (build, evaluate, select):
        command.add_argument("--out", required=True)
        command.add_argument("--case", type=int, choices=CASES)
        if command is not build:
            command.add_argument("--bundle", required=True)
            command.add_argument("--selection-method", choices=SELECTIONS)
    args = parser.parse_args()
    if args.command == "compare-cuts-cpu":
        compare_cuts_cpu(args)
        return

    from ludvig_base import reproducibility

    reproducibility(getattr(args, "seed", 0))
    if args.command == "render-removal-inputs":
        render_removal_inputs(args)
    elif args.command == "prepare":
        with open(args.config) as f:
            config = yaml.safe_load(f)
        apply_case(config, args)
        if args.smoke_dino_cpu and not args.smoke:
            parser.error("--smoke-dino-cpu requires --smoke")
        prepare(args.dataset, args.scene, config, args.out, args.uplift_views, args.smoke,
                args.seed, dino_device="cpu" if args.smoke_dino_cpu else "cuda")
    else:
        downstream(args)


if __name__ == "__main__":
    main()
