Put these files in the project `script/` directory.

Run:
  bash script/ray_ablation.sh ramen lerf_eval
  bash script/core_ablation.sh ramen lerf_eval
  bash script/run_best_dual.sh ramen lerf_eval

Ray grid:
  0.00, 0.05, 0.10, 0.20, 0.30
  fixed core coverage = 0.80

Core grid:
  0.60, 0.70, 0.80, 0.90, 1.00
  fixed ray threshold = 0.10

Outputs:
  logs/ablation/<scene>/ray/
  logs/ablation/<scene>/core/

Each contains:
  results.csv
  results.md
  iou_curve.png
  localization_curve.png
  best_value.txt
  best_summary.txt
  raw evaluation logs

Default selection criterion is IoU uplifted.
This is intentional: Ray/Core are feature-lifting gates, while LUDVIG graph diffusion is downstream.

For diagnostic best-by-diffusion:
  BEST_METRIC=iou_diffusion bash script/ray_ablation.sh ramen lerf_eval
  BEST_METRIC=iou_diffusion bash script/core_ablation.sh ramen lerf_eval
