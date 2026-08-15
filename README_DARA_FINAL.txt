DARA FINAL REPLACEMENT

This package uses ORIGINAL PROJECT FILENAMES, so it is intended for direct replacement
inside your copied DARA project (not your preserved baseline project).

Important correction from the previous package:
- cuda_rasterizer/apply_weights.h is now updated to declare the Ray/Core arguments.
  The previous package kept the old declaration, which could cause a CUDA/C++ compile error.

Distinct original project files modified by the final integration:
1. ludvig_uplift.py
2. utils/solver.py
3. gaussiansplatting/scene/gaussian_model.py
4. gaussiansplatting/submodules/diff-gaussian-rasterization/rasterize_points.cu
5. gaussiansplatting/submodules/diff-gaussian-rasterization/rasterize_points.h
6. gaussiansplatting/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py
7. gaussiansplatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/apply_weights.cu
8. gaussiansplatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/apply_weights.h
9. gaussiansplatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu
10. gaussiansplatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h
11. lerf_uplift.sh
12. lerf_eval.sh
13. scannet.sh

The three shell scripts may live in a scripts/ directory in your local checkout.
Replace them at the same locations where your original files currently live.

LERF:
  bash lerf_uplift.sh ramen baseline
  bash lerf_uplift.sh ramen ray 0.10 0.80
  bash lerf_uplift.sh ramen core 0.10 0.80
  bash lerf_uplift.sh ramen dual 0.10 0.80

  bash lerf_eval.sh ramen lerf_eval baseline
  bash lerf_eval.sh ramen lerf_eval ray 0.10 0.80
  bash lerf_eval.sh ramen lerf_eval core 0.10 0.80
  bash lerf_eval.sh ramen lerf_eval dual 0.10 0.80

ScanNet:
  bash scannet.sh scene0000_00 baseline
  bash scannet.sh scene0000_00 ray 0.10 0.80
  bash scannet.sh scene0000_00 core 0.10 0.80
  bash scannet.sh scene0000_00 dual 0.10 0.80

The LERF CLIP stage STILL loads the DINO-pruned Gaussian set. Only the path changes:
  old: dinov2/gaussians.ply
  new: dinov2/<experiment_name>/gaussians.ply
This preserves the original pruning-consistency intent while preventing ablation runs from overwriting each other.

After replacing CUDA/C++ files, rebuild the extension in dara_env.
