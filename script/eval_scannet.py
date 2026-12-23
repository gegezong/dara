import os
from plyfile import PlyData, PlyElement
import torch.nn.functional as F
import numpy as np
import torch
import json
import argparse
from pathlib import Path

nyu40_dict = {
    0: "unlabeled", 1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair",
    6: "sofa", 7: "table", 8: "door", 9: "window", 10: "bookshelf",
    11: "picture", 12: "counter", 13: "blinds", 14: "desk", 15: "shelves",
    16: "curtain", 17: "dresser", 18: "pillow", 19: "mirror", 20: "floormat",
    21: "clothes", 22: "ceiling", 23: "books", 24: "refrigerator", 25: "television",
    26: "paper", 27: "towel", 28: "showercurtain", 29: "box", 30: "whiteboard",
    31: "person", 32: "nightstand", 33: "toilet", 34: "sink", 35: "lamp",
    36: "bathtub", 37: "bag", 38: "otherstructure", 39: "otherfurniture", 40: "otherprop"
}

# ScanNet 20 classes
scannet19_dict = {
    1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair",
    6: "sofa", 7: "table", 8: "door", 9: "window", 10: "bookshelf",
    11: "picture", 12: "counter", 14: "desk", 16: "curtain",
    24: "refrigerator", 28: "shower curtain", 33: "toilet", 34: "sink",
    36: "bathtub", # 39: "otherfurniture"
}

import numpy as np
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def write_ply(vertex_data, output_path):
    vertices = []
    for vertex in vertex_data:
        r = (vertex['ins_feat_r'] + 1)/2 * 255
        g = (vertex['ins_feat_g'] + 1)/2 * 255
        b = (vertex['ins_feat_b'] + 1)/2 * 255
        new_vertex = (vertex['x'], vertex['y'], vertex['z'], r, g, b)
        vertices.append(new_vertex)

    vertex_dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    new_vertex_data = np.array(vertices, dtype=vertex_dtype)

    el = PlyElement.describe(new_vertex_data, 'vertex')
    PlyData([el], text=True).write(output_path)

def read_labels_from_ply(file_path):
    ply_data = PlyData.read(file_path)
    vertex_data = ply_data['vertex'].data
    # Extract the coordinates and labels of the points. The labels are from 1 to 40 for the NYU40 dataset, with 0 being invalid.
    points = np.vstack([vertex_data['x'], vertex_data['y'], vertex_data['z']]).T
    labels = vertex_data['label']
    return points, labels

def calculate_metrics(gt, pred, total_classes):
    gt = gt.cpu()
    pred = pred.cpu()
    pred[gt == 0] = 0

    ious = torch.zeros(total_classes)

    intersection = torch.zeros(total_classes)
    union = torch.zeros(total_classes)
    correct = torch.zeros(total_classes)
    total = torch.zeros(total_classes)

    for cls in range(1, total_classes):
        intersection[cls] = torch.sum((gt == cls) & (pred == cls)).item()
        union[cls] = torch.sum((gt == cls) | (pred == cls)).item()
        correct[cls] = torch.sum((gt == cls) & (pred == cls)).item()
        total[cls] = torch.sum(gt == cls).item()

    valid_union = union != 0
    ious[valid_union] = intersection[valid_union] / union[valid_union]

    # Only consider the categories that exist in the current scene
    gt_classes = torch.unique(gt)
    valid_gt_classes = gt_classes[gt_classes != 0]  # ignore 0

    # miou
    mean_iou = ious[valid_gt_classes].mean().item()

    # acc
    valid_mask = gt != 0
    correct_predictions = torch.sum((gt == pred) & valid_mask).item()
    total_valid_points = torch.sum(valid_mask).item()
    accuracy = correct_predictions / total_valid_points if total_valid_points > 0 else float('nan')

    class_accuracy = correct / total
    # mAcc.
    mean_class_accuracy = class_accuracy[valid_gt_classes].mean().item()

    return ious, mean_iou, accuracy, mean_class_accuracy


def _fmt_ablation_value(value):
    return f"{int(round(float(value) * 100)):03d}"


def get_dara_experiment_name(mode, ray_threshold, core_coverage, support_fallback=True):
    """Match the experiment-directory naming used by ludvig_uplift.py."""
    if mode == "baseline":
        return "baseline"

    suffix = "_sp" if support_fallback else ""
    if mode == "ray":
        return f"ray_t{_fmt_ablation_value(ray_threshold)}{suffix}"
    if mode == "core":
        return f"core_k{_fmt_ablation_value(core_coverage)}{suffix}"
    if mode == "dual":
        return (
            f"dual_t{_fmt_ablation_value(ray_threshold)}"
            f"_k{_fmt_ablation_value(core_coverage)}{suffix}"
        )
    raise ValueError(f"Unsupported DARA mode: {mode}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    default_text_features = project_root / "assets" / "text_features.json"

    parser = argparse.ArgumentParser(
        description="Evaluate ScanNet features from a DARA experiment directory."
    )
    parser.add_argument(
        "--scene",
        nargs="+",
        default=["scene0140_00"],
        # default=[ 'scene0000_00', 'scene0062_00', 'scene0070_00', 'scene0097_00', 'scene0140_00', 'scene0200_00', 'scene0347_00', 'scene0400_00', 'scene0590_00', 'scene0645_00'],
        help="ScanNet scene name(s). Default: scene0062_00",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "ray", "core", "dual"],
        default="baseline",
        help="DARA mode. Default: baseline",
    )
    parser.add_argument(
        "--ray_threshold",
        type=float,
        default=0.30,
        help="Ray relative threshold used to construct the experiment name. Default: 0.30",
    )
    parser.add_argument(
        "--core_coverage",
        type=float,
        default=0.40,
        help="Core coverage kappa used to construct the experiment name. Default: 0.40",
    )
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Evaluate an old fixed-gate experiment without the '_sp' suffix.",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Exact experiment directory name. Overrides --mode/threshold naming.",
    )
    parser.add_argument(
        "--text_features",
        type=str,
        default=str(default_text_features),
        help="Path to text_features.json. Default: <DARA>/assets/text_features.json",
    )
    args = parser.parse_args()

    scene_list = args.scene

    if args.exp_name is not None:
        experiment_name = args.exp_name
    else:
        experiment_name = get_dara_experiment_name(
            args.mode,
            args.ray_threshold,
            args.core_coverage,
            support_fallback=not args.fixed,
        )

    print(f"[ScanNet Eval] experiment: {experiment_name}")
    print(f"[ScanNet Eval] scenes: {', '.join(scene_list)}")

    siou = 0
    sacc = 0
    for scan_name in scene_list:

        data_dir = f"dataset/scannet/{scan_name}"
        # (1) GT ply    change!
        gt_file_path = f"dataset/scannet/{scan_name}/{scan_name}_vh_clean_2.labels.ply"
        points, labels = read_labels_from_ply(gt_file_path)

        # (2) note: 19 & 15 & 10 classes
        # Given the category ID that needs to be queried (relative to the original NYU40), obtain the corresponding category name.
        target_id = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36]   # 19
        # target_id = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 33, 34]   # 15
        # target_id = [1,2,4,5,6,7,8,9,10,33] # 10

        target_dict = {key: nyu40_dict[key] for key in target_id}
        target_names = list(target_dict.values())

        # (3) update gt label
        # Obtained new point cloud labels, taking 19 categories as an example, where updated_labels are labels 0, 1-19.
        target_id_mapping = {value: index + 1 for index, value in enumerate(target_id)}
        updated_labels = np.zeros_like(labels)
        for original_value, new_value in target_id_mapping.items():
            updated_labels[labels == original_value] = new_value
        updated_gt_labels = torch.from_numpy(updated_labels.astype(np.int64)).cuda()

        # (4) load gaussian ply file
        model_path = os.path.join("logs", "ScanNet", scan_name, experiment_name)
        feature_path = os.path.join(model_path, "features.npy")
        ply_path = os.path.join(data_dir, "gs/point_cloud/iteration_30000/point_cloud.ply")
        ply_data = PlyData.read(ply_path)
        vertex_data = ply_data['vertex'].data
        # NOTE Filter out points based on their opacity values.
        ignored_pts = sigmoid(vertex_data["opacity"]) < 0.1
        updated_gt_labels[ignored_pts] = 0
        print(f"Ignoring {ignored_pts.sum()} points out of {len(ignored_pts)}")

        if not os.path.isfile(feature_path):
            scene_root = os.path.join("logs", "ScanNet", scan_name)
            candidates = []
            if os.path.isdir(scene_root):
                for name in sorted(os.listdir(scene_root)):
                    candidate = os.path.join(scene_root, name, "features.npy")
                    if os.path.isfile(candidate):
                        candidates.append(candidate)
            msg = [
                f"Feature file not found: {feature_path}",
                f"Requested experiment: {experiment_name}",
            ]
            if candidates:
                msg.append("Available feature files:")
                msg.extend([f"  - {p}" for p in candidates])
            raise FileNotFoundError("\n".join(msg))

        print(f"[ScanNet Eval] loading features: {feature_path}")
        lang_feat = torch.from_numpy(np.load(feature_path)).cuda().to(torch.float32)

        # (6) load query text feat.
        with open(args.text_features, 'r') as f:
            data_loaded = json.load(f)
        all_texts = list(data_loaded.keys())
        text_features = torch.from_numpy(np.array(list(data_loaded.values()))).to(torch.float32)  # [num_text, 512]

        query_text_feats = torch.zeros(len(target_names), 512).cuda()
        for i, text in enumerate(target_names):
            feat = text_features[all_texts.index(text)].unsqueeze(0)
            query_text_feats[i] = feat

        # (7) Calculate the cosine similarity and return the ID of the category with the highest value.
        query_text_feats = F.normalize(query_text_feats, dim=1, p=2)
        lang_feat = F.normalize(lang_feat, dim=1, p=2)
        cosine_similarity = torch.matmul(query_text_feats, lang_feat.transpose(0, 1))
        pred = torch.argmax(cosine_similarity, dim=0) + 1 # [num_pts]

        ious, mean_iou, accuracy, mean_acc = calculate_metrics(updated_gt_labels, pred, total_classes=len(target_names)+1)
        print(f"Scene: {scan_name}, mIoU: {mean_iou:.4f}, mAcc.: {mean_acc:.4f}")

        siou += mean_iou
        sacc += mean_acc

    print(f"Average IoU across the {len(scene_list)} scenes:", round(siou/len(scene_list), 4))
    print(f"Average Acc across the {len(scene_list)} scenes:", round(sacc/len(scene_list), 4))
