# DARA 新服务器迁移与复现

本指南使用你本地已有的预训练权重和数据集。旧服务器项目根目录为 `/remote-home/yxy/DARA`。新服务器可以使用任意项目路径，以下示例使用 `$HOME/projects/DARA`。命令适用于 Linux x86-64 Bash，均从项目根目录运行。

## 1. 恢复代码并接入本地资源

~~~bash
mkdir -p "$HOME/projects"
git clone --branch experiment/dara-gate-validation \
  https://github.com/gegezong/dara.git "$HOME/projects/DARA"
cd "$HOME/projects/DARA"
git rev-parse HEAD
~~~

已有离线备份时，可以在空目录中解开 `DARA-01-code-and-records.tar.gz`，用其中的 `DARA-git.bundle` 替换上述 clone 命令中的 GitHub URL。该归档记录的代码提交为 `b290a1172b8d5f56ebf02c4387ca8bfa81945d76`。需要历史记录时，在刚恢复的项目根目录运行 `tar -xf /path/to/DARA-local-records.tar`。

用你自己的传输方式把已有文件放到新服务器。同一磁盘中可直接在项目根下放置 `dataset/` 和 `checkpoints/`。如果资源集中存放在另一个目录，从项目根运行以下命令，把 `dara_assets` 改成实际路径。命令保留现有目录和链接。

~~~bash
dara_assets="$HOME/dara-assets"
for folder in dataset checkpoints; do
  if [ -e "$folder" ] || [ -L "$folder" ]; then
    ls -ld "$folder"
  elif [ -d "$dara_assets/$folder" ]; then
    ln -s "$dara_assets/$folder" "$folder"
  else
    printf '缺少资源目录 %s\n' "$dara_assets/$folder" >&2
  fi
done
~~~

## 2. 权重路径

以下路径相对于项目根，与 [论文配置](../configs/dara_paper.yaml) 一致。保留文件名、大小写和目录层级。

~~~text
checkpoints/
├── dinov2_vitg14_reg4_pretrain.pth
├── CLIP-ViT-B-16/
│   └── open_clip_model.safetensors
└── sam_vit_h_4b8939.pth
~~~

| 文件 | 用途 |
| --- | --- |
| `dinov2_vitg14_reg4_pretrain.pth` | DINOv2 ViT-g/14，带四个 registers |
| `CLIP-ViT-B-16/open_clip_model.safetensors` | OpenCLIP ViT-B/16 |
| `sam_vit_h_4b8939.pth` | SAM ViT-H，用于 2D SAM 细化 |

旧服务器同目录还存在 CLIP 的 `.bin`、模型配置和 tokenizer 文件、`sam2_hiera_large.pt` 以及 `Qwen2.5-VL-7B-Instruct/`。以上三份权重足以满足本指南中的模型文件路径。DINOv2 YAML 配置 `dinov2/configs/vitg14_reg_pretrain.yaml` 和 ScanNet 的 `assets/text_features.json` 随 Git 仓库提供。

可在完成传输后核对旧服务器 Ramen 预检查记录中的 SHA-256。命令只读，大权重的校验耗时取决于存储速度。

~~~bash
sha256sum -c <<'EOF'
746ecb8c6301c645c5c855be91687d274587d6e48fdaec4a729753160b34a283  checkpoints/dinov2_vitg14_reg4_pretrain.pth
3f25d29d3cc74e1d25d47e0593b4dd0864ced1e9b4d8e486a247ca4502f227f1  checkpoints/CLIP-ViT-B-16/open_clip_model.safetensors
a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e  checkpoints/sam_vit_h_4b8939.pth
EOF
~~~

## 3. 数据集目录

### LERF-OVS

每个场景使用各自原始 30,000 次迭代的重建 PLY、COLMAP 相机和参考图像。旧服务器上的文件数如下，可据此核对本地副本。

| 场景 | 参考图像 | LabelMe 视角 |
| --- | ---: | ---: |
| `figurines` | 299 | 4 |
| `ramen` | 131 | 7 |
| `teatime` | 177 | 6 |
| `waldo_kitchen` | 187 | 5 |

~~~text
dataset/lerf_ovs/
├── <scene>/
│   ├── images/
│   ├── sparse/0/
│   │   ├── cameras.bin
│   │   ├── images.bin
│   │   ├── points3D.bin
│   │   └── points3D.ply
│   └── gs/point_cloud/iteration_30000/point_cloud.ply
└── label/<scene>/
    ├── frame_*.json
    └── frame_*.jpg
~~~

`label/<scene>/frame_*.json` 保存 LabelMe 多边形，同名 JPG 是参考照片。原服务器未找到 OpenGaussian 独立的逐视角、逐目标 JPG 掩码。当前默认 LERF-OVS 评估使用 LabelMe 协议。如果你另外持有官方掩码，保留 `gt/<view>/<query>.jpg` 层级，在 3D 评估时传入 `--opengaussian-gt /path/to/<scene>/gt`。结果中的 GT 协议应随指标保存。

### ScanNet-v2

十个场景为 `scene0000_00`、`scene0062_00`、`scene0070_00`、`scene0097_00`、`scene0140_00`、`scene0200_00`、`scene0347_00`、`scene0400_00`、`scene0590_00` 和 `scene0645_00`。请保留原始 PLY 的顶点顺序和坐标系。

~~~text
dataset/scannet/<scene>/
├── color/
├── transforms_train.json
├── transforms_test.json
├── language_features/
│   ├── <view>_s.npy
│   └── <view>_f.npy
├── points3d.ply
├── <scene>_vh_clean_2.labels.ply
└── gs/point_cloud/iteration_30000/point_cloud.ply
~~~

`color/` 中的图像路径对应 `transforms_train.json` 中的 `file_path`，例如 `color/0` 对应 `color/0.jpg` 或 `color/0.png`。上例的语义特征为 `language_features/0_s.npy` 和 `language_features/0_f.npy`。这两类文件是现有 OpenGaussian 视角特征，应随已有 ScanNet 数据恢复。旧服务器十个场景共检查到 1,171 组训练视角特征。仅迁移 LERF-OVS 时可以跳过 ScanNet。

## 4. 用 CPU 检查目录

以下检查使用系统 Python 3，无需安装项目依赖。参数可选择 `lerf`、`scannet` 或 `all`，以及 `all` 或某个具体场景。检查所有权重和所选场景的布局，输出 LERF 的图像及 LabelMe 文件数、ScanNet 的训练视角图像及特征配对数。可用第 2 节的 SHA-256 另行确认权重内容。

~~~bash
python3 - all all <<'PY'
import json
import sys
from pathlib import Path

lerf_scenes = ["figurines", "ramen", "teatime", "waldo_kitchen"]
scannet_scenes = [
    "scene0000_00", "scene0062_00", "scene0070_00", "scene0097_00",
    "scene0140_00", "scene0200_00", "scene0347_00", "scene0400_00",
    "scene0590_00", "scene0645_00",
]
dataset, scene_filter = sys.argv[1:]
scenes = {
    "lerf": lerf_scenes,
    "scannet": scannet_scenes,
    "all": lerf_scenes + scannet_scenes,
}
if dataset not in scenes or scene_filter not in ["all", *scenes[dataset]]:
    sys.exit("用法：python3 - {lerf|scannet|all} {<scene>|all}")

missing = []
def check(path):
    if path.is_file() and path.stat().st_size:
        return True
    missing.append(str(path))
    return False

for name in (
    "dinov2_vitg14_reg4_pretrain.pth",
    "CLIP-ViT-B-16/open_clip_model.safetensors",
    "sam_vit_h_4b8939.pth",
):
    check(Path("checkpoints") / name)

for scene in scenes[dataset]:
    if scene_filter not in ("all", scene):
        continue
    run_root = Path("dataset") / ("lerf_ovs" if scene in lerf_scenes else "scannet")
    project = run_root / scene
    check(project / "gs/point_cloud/iteration_30000/point_cloud.ply")
    if scene in lerf_scenes:
        for name in ("cameras.bin", "images.bin", "points3D.bin", "points3D.ply"):
            check(project / "sparse/0" / name)
        images = sorted(
            p for p in (project / "images").glob("*")
            if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
        )
        labels = sorted((run_root / "label" / scene).glob("frame_*.json"))
        if not images:
            missing.append(f"{project}/images/：未找到参考图像")
        if not labels:
            missing.append(f"{run_root}/label/{scene}/frame_*.json")
        for image in images:
            check(image)
        for label in labels:
            check(label)
            check(label.with_suffix(".jpg"))
        print(f"LERF-OVS {scene}: {len(images)} 张参考图像，{len(labels)} 个 LabelMe 视角")
    else:
        check(Path("assets/text_features.json"))
        check(project / "transforms_test.json")
        check(project / "points3d.ply")
        check(project / f"{scene}_vh_clean_2.labels.ply")
        poses = project / "transforms_train.json"
        if not check(poses):
            continue
        frames = json.loads(poses.read_text())["frames"]
        if not frames:
            missing.append(f"{poses}：训练视角列表为空")
        colors = 0
        pairs = 0
        for frame in frames:
            view = Path(frame["file_path"])
            candidates = [project / f"{view}{ext}" for ext in (".jpg", ".png")]
            if any(path.is_file() and path.stat().st_size for path in candidates):
                colors += 1
            else:
                missing.append(f"{project / view}{{.jpg,.png}}")
            masks = check(project / "language_features" / f"{view.stem}_s.npy")
            features = check(project / "language_features" / f"{view.stem}_f.npy")
            pairs += masks and features
        print(f"ScanNet-v2 {scene}: {colors}/{len(frames)} 张图像，{pairs}/{len(frames)} 组训练视角特征")

if missing:
    paths = list(dict.fromkeys(missing))
    for path in paths[:30]:
        print(f"缺少或为空 {path}", file=sys.stderr)
    sys.exit(f"共 {len(paths)} 项检查失败，最多显示 30 项。")
print("所选数据目录和权重文件通过结构检查。")
PY
~~~

## 5. 配置 Python 并构建 CUDA 扩展

### 创建或激活环境

根目录 [environment.yml](../environment.yml) 定义 Conda 环境并安装 [requirements.txt](../requirements.txt)。依赖基准来自 Ramen 预检查和服务器上的 `dara_env`。本环境适用于 Linux x86-64 和 CPython 3.11。模型权重和数据仍通过第 2、3 节的目录接入。

| 组件 | 参考版本 |
| --- | --- |
| Python | 3.11.15 |
| PyTorch / torchvision | 2.5.1+cu118 / 0.20.1+cu118 |
| xFormers | 0.0.29.post1，CUDA 11.8 wheel |
| NumPy / SciPy / scikit-learn | 1.26.4 / 1.17.1 / 1.8.0 |
| OpenCLIP / SAM | open-clip-torch 3.3.0 / Segment Anything 1.0，固定 Git 提交 |
| PyMaxflow | 1.3.2 |
| 参考 CUDA Toolkit / GCC | 11.8.89 / 11.4.0 |

GPU 相关的 Python 包使用 PyTorch 官方 CUDA 11.8 wheel。 [PyTorch 旧版本安装说明](https://pytorch.org/get-started/previous-versions/) · [xFormers CUDA 11.8 安装包索引](https://download.pytorch.org/whl/cu118/xformers/)

~~~bash
conda env create -f environment.yml
conda activate dara_env
cp -n .env.example .env
source script/activate_dara.sh
python -m pip check
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
~~~

在当前服务器可直接运行 `conda activate dara_env_env`。PyMaxflow 1.3.2 已装入该环境，CPU 图割可从环境内直接导入。已有兼容的 Python 3.11 虚拟环境时，也可以在项目根目录执行 `python -m pip install -r requirements.txt`。独立的 `gaussiansplatting/environment.yml` 属于重建子项目。论文配置使用 SAM ViT-H，早期使用 SAM2 的任务需另外配置 SAM2。

[.env.example](../.env.example) 可复制为本机 `.env`，保存 CUDA Toolkit 路径和编译并行度。[`script/activate_dara.sh`](../script/activate_dara.sh) 负责加载本机设置，并优先从当前仓库加载 rasterizer。GPU 编号和计算能力按实际分配设置。Git 已忽略 `.env`。

### 编译 CUDA 扩展

有已预留的 NVIDIA GPU 后，在新服务器编译项目内的 rasterizer 和 `simple_knn`。设定实际 CUDA Toolkit 路径和物理 GPU 编号，这里以物理 GPU 0、Toolkit 11.8 为例。旧服务器编译产物与当时的 Python、PyTorch 和 CUDA 环境绑定，迁移时随当前环境重新构建。

~~~bash
nvidia-smi
source script/activate_dara.sh
export CUDA_HOME=/usr/local/cuda-11.8
"$CUDA_HOME/bin/nvcc" --version
export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; a, b = torch.cuda.get_device_capability(0); print(f"{a}.{b}")')"

python -m pip install --no-build-isolation ./gaussiansplatting/submodules/simple-knn
bash script/build_dara_strict.sh
python -c 'import torch; from simple_knn._C import distCUDA2; from utils.dara_artifacts import local_extension_info; print(local_extension_info()["path"])'
~~~

`nvidia-smi` 检查 GPU 和驱动，`nvcc --version` 确认工具链。换用 CUDA 11.8 工具链不支持的 GPU 时，需按新卡的支持范围确定 Toolkit、PyTorch 和 xFormers 的兼容组合，并重新构建。新终端中运行实验前，进入项目根目录，激活环境并运行 `source script/activate_dara.sh`。GPU 任务按实际分配设置 `CUDA_VISIBLE_DEVICES`。

## 6. 用 Ramen 验证新服务器

### GPU 快速验证

下面针对最小范围的场景准备和定位评估给出迁移后诊断命令。输出目录是独立生成的，诊断结果应保留为 smoke 产物。

~~~bash
set -e
mkdir -p logs
run="$(mktemp -d "$PWD/logs/migration-ramen-smoke-XXXXXX")"
python script/dara_paper.py prepare --dataset lerf --scene ramen \
  --config configs/dara_paper.yaml --smoke --out "$run/bundle"
python script/dara_paper.py evaluate --task localization \
  --bundle "$run/bundle" --smoke --out "$run/localization"
printf 'Smoke 产物目录 %s\n' "$run"
~~~

### 完整 Ramen 实验

等 GPU 资源可用且迁移验证通过后，再运行下列命令。所有实验复用同一个完整 bundle。SAM ViT-H 沿用论文配置的三次重复。这里默认采用已恢复的 LabelMe 数据。

~~~bash
set -e
mkdir -p logs
run="$(mktemp -d "$PWD/logs/migration-ramen-full-XXXXXX")"
git rev-parse HEAD > "$run/git-commit.txt"
python script/dara_paper.py prepare --dataset lerf --scene ramen \
  --config configs/dara_paper.yaml --out "$run/bundle"
python script/dara_paper.py evaluate --task localization \
  --bundle "$run/bundle" --out "$run/localization"
python script/dara_paper.py evaluate --task 2d \
  --bundle "$run/bundle" --out "$run/seg2d"
python script/dara_paper.py evaluate --task 2d --sam \
  --bundle "$run/bundle" --out "$run/seg2d_sam"
for method in threshold fixed_gc rm_fixed_gc qsg_cut; do
  python script/dara_paper.py evaluate --task 3d --selection-method "$method" \
    --bundle "$run/bundle" --out "$run/seg3d_$method"
done
printf '完整实验产物目录 %s\n' "$run"
~~~

每项评估在对应目录写出 `metrics.json`，可带同一 bundle 的 manifest 归档。更多 ScanNet、统计和编辑实验入口见 [项目 README](../README.md) 和 [CPU 返修记录](../DARA_REVISION_CPU_PROGRESS.md)。

## 7. 恢复历史产物

如果有旧的场景 bundle 或备份包，请把历史结果放在单独的目录。论文版 bundle 的 manifest 含旧服务器的绝对输入路径和内容指纹，换目录后直接重算文本相关性可能找不到原路径。完整实验应在新路径下重新执行 `prepare`，并保留旧 manifest 以供追溯。历史 `relevance.npz` 与 bundle 的 `feature_identity` 一致时，可以直接在 CPU 复核图割。

~~~bash
dara_history="$HOME/dara-history"
CUDA_VISIBLE_DEVICES="" python -m script.dara_paper compare-cuts-cpu \
  --bundle "$dara_history/bundle" \
  --relevance "$dara_history/relevance.npz" \
  --out logs/migration-cuts
~~~

如果备份了旧日志和历史缓存，`DARA-03-strict-history-caches.tar` 内包含原来位于 `/tmp/dara_completion_artifacts` 和 `/tmp/dara_completion_final` 的内容。旧日志中的绝对软链接可以在归档副本中按目标位置重新指向，保留对应的实验配置和 manifest。
