"""Build and reload DARA paper feature artifacts from unmodified 3DGS scenes."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from diffusion.dara_graph import BaseGraph, build_base_graph, propagate_clip
from utils.config import config_to_instance
from utils.dara_artifacts import file_hash, identity, input_manifest, local_extension_info, runtime_sources
from utils.dara_gate import strict_config, uplifting_strict
from utils.dara_semantics import validate_indices

LERF_SCENES = ("figurines", "ramen", "teatime", "waldo_kitchen")
SCANNET_SCENES = (
    "scene0000_00", "scene0062_00", "scene0070_00", "scene0097_00",
    "scene0140_00", "scene0200_00", "scene0347_00", "scene0400_00",
    "scene0590_00", "scene0645_00",
)
SOURCES = [
    "utils/dara_paper.py", "utils/dara_gate.py", "utils/dara_cameras.py",
    "utils/dara_artifacts.py", "utils/image.py", "diffusion/dara_graph.py",
    "gaussiansplatting/scene/gaussian_model.py",
]


def scene_source(dataset, scene):
    scenes = LERF_SCENES if dataset == "lerf" else SCANNET_SCENES
    if scene not in scenes:
        raise ValueError(f"Unknown {dataset} benchmark scene {scene}")
    root = Path("dataset") / ("lerf_ovs" if dataset == "lerf" else "scannet") / scene
    return root, root / "gs/point_cloud/iteration_30000/point_cloud.ply"


def load_scene(ply):
    from gaussiansplatting.scene import GaussianModel

    scene = GaussianModel(0)
    scene.load_ply(str(ply))
    for name in ("_xyz", "_opacity", "_scaling", "_rotation", "_features_dc", "_features_rest"):
        getattr(scene, name).requires_grad_(False)
    scene.max_radii2D = torch.zeros(len(scene._xyz), device=scene._xyz.device)
    return scene


def native_resolution(dataset, scene, root, config):
    if dataset == "scannet":
        cameras = json.loads((root / "transforms_train.json").read_text())
        return cameras["h"], cameras["w"]
    sizes = set()
    for path in (Path(config["evaluation"]["lerf_annotations"]) / scene).glob("frame_*.json"):
        info = json.loads(path.read_text())["info"]
        sizes.add((info["height"], info["width"]))
    if len(sizes) != 1:
        raise ValueError("LERF evaluation requires a single annotation resolution per scene")
    return sizes.pop()


def feature_sources(dataset, root, config, smoke=False, dino_device="cuda"):
    models = config["models"]
    if (models["dino"], models["clip"], models["sam"]) != (
        "dinov2_vitg14_reg", "ViT-B-16", "vit_h"
    ):
        raise ValueError("Paper path requires DINOv2 ViT-g/14 registers, OpenCLIP ViT-B/16 and SAM ViT-H")
    with open(models["dino_cfg"]) as f:
        architecture = yaml.safe_load(f)["student"]
    if (architecture["arch"], architecture["patch_size"], architecture.get("num_register_tokens")) != (
        "vit_giant2", 14, 4
    ):
        raise ValueError("The DINO definition must load the ViT-g/14 four-register checkpoint")
    source = config["evaluation"]["scannet_clip_source"]
    if source not in ("opengaussian", "online"):
        raise ValueError("ScanNet CLIP source must be opengaussian or online")
    directory = root / ("images" if dataset == "lerf" else "color")
    dino = dict(name="predictors.dino.DINOv2Dataset", dino_cfg=models["dino_cfg"],
                dino_ckpt=models["dino_ckpt"], n_components=models["dino_pca_components"],
                inference_mode=True, bounded_pca=True, model_device=dino_device, resize_to_camera=smoke)
    if dataset == "scannet" and source == "opengaussian":
        # The upstream loader resolves images → language_features.
        return (dino, directory), (dict(name="predictors.scannet.ScanNetDataset", resize_to_camera=True), root / "images")
    clip = dict(name="predictors.clip.CLIPDataset", clip_ckpt=models["clip_ckpt"],
                batch_size=models["clip_batch_size"], resize_to_camera=smoke)
    return (dino, directory), (clip, directory)


def gate_settings(config):
    gate, support = config["dara_gate"], config["support_filter"]
    return strict_config(dict(
        ray_gate=gate["enable_ray_gate"], core_gate=gate["enable_projection_gate"],
        ray_threshold=gate["tau_r"], ray_absolute=gate["tau_a"], core_coverage=gate["kappa"],
        support_drop_fraction=support["discard_ratio"],
        gaussian_count_threshold=support["gaussian_count_threshold"],
    ))


def profile_start():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def profile_end(start):
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter() - start, gpu=torch.cuda.get_device_name(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


@torch.no_grad()
def prepare(dataset, scene, config, out, view_names=None, smoke=False, seed=0, dino_device="cuda"):
    from utils.dara_cameras import load_cameras

    root, ply = scene_source(dataset, scene)
    extension = local_extension_info()
    start = profile_start()
    height, width = native_resolution(dataset, scene, root, config)
    if smoke:
        height, width = round(256 * height / width), 256
    cameras = load_cameras(root, height, width, names=view_names, max_views=2 if smoke else None)
    gaussians = load_scene(ply)
    gate = gate_settings(config)
    feature_inputs = feature_sources(dataset, root, config, smoke, dino_device)
    manifests = [input_manifest(f, d, cameras, seed) for f, d in feature_inputs]
    sources = runtime_sources(SOURCES)
    source_sha = file_hash(ply)
    inputs = {
        "dataset": dataset, "scene": scene, "source_sha256": source_sha,
        "gate": gate, "graph": config["graph"], "propagation": config["feature_propagation"],
        "feature_inputs": manifests, "extension": extension["binary_sha256"],
        "sources": sources["sha256"], "smoke": smoke,
    }
    # Include the projection matrix as well as the camera pose in artifact identity.
    inputs["projections"] = [c.full_proj_transform.cpu().tolist() for c in cameras]
    key = identity(inputs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    support_by_modality = {}
    audits = {}
    stages = {}
    dino, clip = None, None
    params = {k: v for k, v in gate.items() if k not in ("mode", "experiment_name", "implementation")}
    for modality, (feature_cfg, directory) in zip(("dino", "clip"), feature_inputs):
        stage_start = profile_start()
        print(f"Uplifting {modality} from {len(cameras)} views", flush=True)
        dataset_impl = config_to_instance(
            directory=str(directory), scene=scene, cameras=cameras, gaussian=gaussians,
            height=height, width=width, render_fn=None, **feature_cfg,
        )
        features, modality_keep, audit = uplifting_strict(iter(dataset_impl), gaussians, **params)
        del dataset_impl
        support_by_modality[modality] = audit.pop("support")
        audits[modality] = audit
        if modality == "dino":
            keep = modality_keep
            dino = features[keep]
        else:
            torch.testing.assert_close(support_by_modality["dino"], support_by_modality["clip"],
                                       # The CUDA rasterizer accumulates support
                                       # with atomics.  Repeating the identical
                                       # geometry can differ by a few 1e-4 in
                                       # relative terms across launches.  This
                                       # tolerance keeps the invariant strict
                                       # while accepting that numerical noise.
                                       rtol=5e-4, atol=2e-5)
            clip = features[keep]
        del features
        stages[modality] = profile_end(stage_start)
        torch.cuda.empty_cache()
    stage_start = profile_start()
    graph = build_base_graph(gaussians._xyz[keep], dino, k=config["graph"]["knn_k"],
                             sigma_d=config["graph"]["sigma_d"])
    final_clip = propagate_clip(clip, graph, **config["feature_propagation"])
    stages["graph_and_propagation"] = profile_end(stage_start)
    if not torch.isfinite(final_clip).all():
        raise ValueError("Nonfinite optimized features")
    for name, values in dict(original_ids=keep, dino=dino, clip_initial=clip, clip=final_clip,
                             support=support_by_modality["dino"]).items():
        np.save(out / (name + ".npy"), values.cpu().numpy())
    np.savez(out / "base_graph.npz", u=graph.u, v=graph.v, affinity=graph.affinity)
    meta = dict(schema="dara_paper_v1", identity=key, inputs=inputs, config=config,
                original_gaussians=len(gaussians._xyz), semantic_gaussians=len(keep),
                undirected_edges=len(graph.u), source_ply=str(ply.resolve()),
                reference_scope="all" if not smoke and view_names is None else "subset",
                support_filter_triggered=len(gaussians._xyz) > gate["gaussian_count_threshold"],
                stage_profiles=stages, wall_seconds=time.perf_counter() - start,
                **{key: max(stage[key] for stage in stages.values())
                   for key in ("peak_allocated_bytes", "peak_reserved_bytes")},
                runtime_sources=sources, extension=extension, aggregate_audits=audits,
                artifacts={p.name: file_hash(p) for p in out.iterdir()})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(f"Paper bundle {out} with {len(keep)} semantic nodes", flush=True)
    return meta


def load_features(path, with_graph=False, device="cuda"):
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if meta.get("schema") != "dara_paper_v1" or meta["identity"] != identity(meta["inputs"]):
        raise ValueError("Invalid paper feature manifest")
    config, inputs = meta["config"], meta["inputs"]
    if (gate_settings(config) != inputs["gate"] or config["graph"] != inputs["graph"] or
            config["feature_propagation"] != inputs["propagation"]):
        raise ValueError("Paper bundle feature settings disagree with its identity")
    names = ["clip.npy", "original_ids.npy"] + (["base_graph.npz"] if with_graph else [])
    for name in names:
        if meta["artifacts"][name] != file_hash(path / name):
            raise ValueError(f"Corrupted paper artifact {name}")
    ids = torch.from_numpy(np.load(path / "original_ids.npy")).to(device)
    clip = torch.from_numpy(np.load(path / "clip.npy")).to(device)
    validate_indices(ids, meta["original_gaussians"])
    if clip.ndim != 2 or clip.dtype != torch.float32 or len(ids) != len(clip) or not torch.isfinite(clip).all():
        raise ValueError("Invalid optimized CLIP node features")
    graph = None
    if with_graph:
        with np.load(path / "base_graph.npz") as edges:
            graph = BaseGraph(len(ids), edges["u"], edges["v"], edges["affinity"])
    return meta, ids, clip, graph
