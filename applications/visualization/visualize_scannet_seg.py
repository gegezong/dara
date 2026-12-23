"""
ScanNet 语义分割可视化。

把 uplift 后的 per-Gaussian CLIP 特征（features.npy）与文本特征（assets/text_features.json）
做余弦相似度，取 argmax 得到每个高斯的语义类别，再用 NYU40 调色板上色，输出：

  1. 3D 彩色点云 PLY（预测结果，可选同时输出 GT），可用 CloudCompare / MeshLab / Open3D 打开；
  2. （可选 --render）从相机视角渲染的 2D 语义分割图。

用法：
    # 只出 3D 彩色点云（无需 CUDA）
    python script/visualize_scannet_seg.py --scene scene0000_00

    # 同时渲染 2D 语义分割图（需要 CUDA + gaussiansplatting 编译好）
    python script/visualize_scannet_seg.py --scene scene0000_00 --render --num-views 5

前置条件：
    1. 解压语言特征：dataset/scannet/<scene>/language_features.zip -> language_features/
    2. 已跑过 uplifting，得到 logs/ScanNet/<scene>/features.npy：bash script/scannet.sh <scene>
"""
import os
import json
import argparse

import numpy as np
import torch
from plyfile import PlyData, PlyElement


# ---------------------------------------------------------------------------
# NYU40 类别名与调色板（与 eval_scannet.py 保持一致）
# ---------------------------------------------------------------------------
NYU40_NAMES = {
    0: "unlabeled", 1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair",
    6: "sofa", 7: "table", 8: "door", 9: "window", 10: "bookshelf",
    11: "picture", 12: "counter", 13: "blinds", 14: "desk", 15: "shelves",
    16: "curtain", 17: "dresser", 18: "pillow", 19: "mirror", 20: "floormat",
    21: "clothes", 22: "ceiling", 23: "books", 24: "refrigerator", 25: "television",
    26: "paper", 27: "towel", 28: "showercurtain", 29: "box", 30: "whiteboard",
    31: "person", 32: "nightstand", 33: "toilet", 34: "sink", 35: "lamp",
    36: "bathtub", 37: "bag", 38: "otherstructure", 39: "otherfurniture", 40: "otherprop",
}

# 标准 NYU40 调色板（ScanNet benchmark 常用），id -> (r, g, b)
NYU40_COLORS = {
    0: (0, 0, 0),
    1: (174, 199, 232), 2: (152, 223, 138), 3: (31, 119, 180), 4: (255, 187, 120),
    5: (188, 189, 34), 6: (140, 86, 75), 7: (255, 152, 150), 8: (214, 39, 40),
    9: (197, 176, 213), 10: (148, 103, 189), 11: (196, 156, 148), 12: (23, 190, 207),
    13: (178, 76, 76), 14: (247, 182, 210), 15: (66, 188, 102), 16: (219, 219, 141),
    17: (140, 57, 197), 18: (202, 185, 52), 19: (51, 176, 203), 20: (200, 54, 131),
    21: (92, 193, 61), 22: (78, 71, 183), 23: (172, 114, 82), 24: (255, 127, 14),
    25: (91, 163, 138), 26: (153, 98, 156), 27: (140, 153, 101), 28: (158, 218, 229),
    29: (100, 125, 154), 30: (178, 127, 135), 31: (120, 185, 128), 32: (146, 111, 194),
    33: (44, 160, 44), 34: (112, 128, 144), 35: (96, 207, 209), 36: (227, 119, 194),
    37: (213, 92, 212), 38: (94, 106, 211), 39: (82, 84, 163), 40: (100, 85, 144),
}

TARGET_SETS = {
    "10": [1, 2, 4, 5, 6, 7, 8, 9, 10, 33],
    "15": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 33, 34],
    "19": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36],
}


def load_text_features(path):
    """读取 CLIP 文本特征 json，返回 (names: list, feats: np.ndarray [T, 512])。"""
    with open(path, "r") as f:
        data = json.load(f)
    names = list(data.keys())
    feats = np.array(list(data.values()), dtype=np.float32)
    return names, feats


def read_gaussian_ply(path):
    """读取训练好的 Gaussian ply，返回 (xyz [N,3], opacity [N])（opacity 为 sigmoid 后）。"""
    v = PlyData.read(path)["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))  # sigmoid
    return xyz, opacity


def read_labels_ply(path):
    """读取 ScanNet GT labels.ply，返回 (xyz [N,3], labels [N])。"""
    v = PlyData.read(path)["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    labels = v["label"].astype(np.int64)
    return xyz, labels


def write_colored_ply(xyz, nyu_labels, out_path):
    """把点云按 NYU40 label 上色，写为二进制 PLY。"""
    colors = np.array([NYU40_COLORS[int(l)] for l in nyu_labels], dtype=np.uint8)
    vertex = np.zeros(len(xyz), dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("label", "u2"),
    ])
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    vertex["label"] = nyu_labels.astype(np.uint16)
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(out_path)
    print(f"Saved {len(xyz)} points -> {out_path}")


def compute_pred_labels(lang_feat, text_names, text_feats, target_id):
    """每个高斯与 target 文本特征做余弦相似度，取 argmax，返回 NYU40 id 标签 [N]。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lang = torch.from_numpy(lang_feat).to(device, torch.float32)
    text = torch.from_numpy(text_feats).to(device, torch.float32)

    target_names = [NYU40_NAMES[t] for t in target_id]
    idx = [text_names.index(n) for n in target_names]
    query = text[idx]  # [K, 512]

    lang = torch.nn.functional.normalize(lang, dim=1)
    query = torch.nn.functional.normalize(query, dim=1)
    sim = query @ lang.T  # [K, N]
    pred_class = sim.argmax(dim=0).cpu().numpy()  # 0..K-1
    # 类别索引 -> NYU40 id（0 留给 unlabeled/低不透明度）
    nyu_labels = np.array([target_id[c] for c in pred_class], dtype=np.int64)
    return nyu_labels, target_names


def print_legend(nyu_labels, target_id, target_names):
    print("\n== 类别图例 (label -> 颜色/名称) ==")
    for i, (tid, name) in enumerate(zip(target_id, target_names), start=1):
        r, g, b = NYU40_COLORS[tid]
        count = int((nyu_labels == tid).sum())
        print(f"  {i:2d}  {name:<16s} #{r:02x}{g:02x}{b:02x}  {count} points")


def render_semantic_images(args, nyu_labels, target_id):
    """从相机视角渲染 2D 语义分割图（需要 CUDA）。"""
    from ludvig_base import LUDVIGBase

    # Scene 加载时会向 logdir 写 cameras.json / input.ply，需确保目录存在。
    os.makedirs(os.path.join(args.model_root, args.scene), exist_ok=True)

    base = LUDVIGBase(argparse.Namespace(
        config="configs/opengaussian_scannet.yaml",
        tag=args.scene,
        colmap_dir=os.path.join(args.data_root, args.scene),
        gs_source=os.path.join(
            args.data_root, args.scene,
            "gs/point_cloud/iteration_30000/point_cloud.ply",
        ),
        height=968,
        width=1296,
    ))
    cameras = base.colmap_cameras
    if args.num_views is not None:
        cameras = cameras[: args.num_views]

    # 每个高斯上色（unlabeled 用黑色背景即可）
    colors = np.array([NYU40_COLORS[int(l)] for l in nyu_labels], dtype=np.float32) / 255.0
    colors = torch.from_numpy(colors).cuda()
    base.save_images(colors, name="seg", cameras=cameras, pca=False)
    print(f"Rendered {len(cameras)} semantic images -> {os.path.join(base.logdir, 'features', 'seg')}")


def main():
    parser = argparse.ArgumentParser(description="Visualize ScanNet 3D semantic segmentation.")
    parser.add_argument("--scene", default="scene0000_00")
    parser.add_argument("--data-root", default="dataset/scannet")
    parser.add_argument("--model-root", default="logs/ScanNet",
                        help="uplift 输出根目录，features.npy 默认位于 <model-root>/<scene>/features.npy")
    parser.add_argument("--features-path", default=None,
                        help="直接指定 features.npy 的完整路径，优先级高于 --model-root/--scene。"
                             "例如：logs/ScanNet/scene0097_00/baseline/features.npy")
    parser.add_argument("--text-features", default="assets/text_features.json")
    parser.add_argument("--target-set", choices=["10", "15", "19"], default="10")
    parser.add_argument("--out-dir", default=None,
                        help="PLY 输出目录，默认 <model-root>/<scene>/vis")
    parser.add_argument("--render", action="store_true", help="渲染 2D 语义分割图（需 CUDA）")
    parser.add_argument("--num-views", type=int, default=None, help="渲染视角数（默认全部）")
    args = parser.parse_args()

    target_id = TARGET_SETS[args.target_set]

    # 1) 读取 uplift 特征
    feat_path = args.features_path or os.path.join(args.model_root, args.scene, "features.npy")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(
            f"未找到 {feat_path}。请先解压 language_features.zip 并运行 "
            f"`bash script/scannet.sh {args.scene}` 完成 uplifting，"
            f"或用 --features-path 直接指定 features.npy 的位置。"
        )
    lang_feat = np.load(feat_path)

    # 2) 读取高斯点云（xyz + opacity）
    ply_path = os.path.join(
        args.data_root, args.scene, "gs/point_cloud/iteration_30000/point_cloud.ply"
    )
    xyz, opacity = read_gaussian_ply(ply_path)
    assert len(xyz) == len(lang_feat), (
        f"features.npy({len(lang_feat)}) 与高斯数量({len(xyz)})不一致"
    )

    # 3) 计算每个高斯的语义标签
    text_names, text_feats = load_text_features(args.text_features)
    nyu_labels, target_names = compute_pred_labels(lang_feat, text_names, text_feats, target_id)

    # 低不透明度的高斯置为 unlabeled（与 eval_scannet.py 的 0.1 阈值一致）
    ignored = opacity < 0.1
    nyu_labels[ignored] = 0
    print(f"Ignoring {ignored.sum()} low-opacity points out of {len(xyz)}")

    print_legend(nyu_labels, target_id, target_names)

    # 4) 写预测彩色 PLY（默认输出到 features.npy 同目录下的 vis/）
    out_dir = args.out_dir or os.path.join(os.path.dirname(feat_path), "vis")
    os.makedirs(out_dir, exist_ok=True)
    write_colored_ply(xyz, nyu_labels, os.path.join(out_dir, f"{args.scene}_pred.ply"))

    # 5) 可选：写 GT 彩色 PLY 作对照
    gt_path = os.path.join(args.data_root, args.scene, f"{args.scene}_vh_clean_2.labels.ply")
    if os.path.exists(gt_path):
        gt_xyz, gt_labels = read_labels_ply(gt_path)
        write_colored_ply(gt_xyz, gt_labels, os.path.join(out_dir, f"{args.scene}_gt.ply"))

    # 6) 可选：渲染 2D 语义图
    if args.render:
        render_semantic_images(args, nyu_labels, target_id)


if __name__ == "__main__":
    main()
