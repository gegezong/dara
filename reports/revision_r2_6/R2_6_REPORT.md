# R2.6 Per-scene evaluation statistics

## Status

Completed with a CPU-only inventory of the current local annotations, camera files,
original 3DGS PLY files, ScanNet GT PLY files, and the existing evaluator protocol.
No DINOv2, CLIP, SAM, feature uplift, rendering, or CUDA experiment was started.

## Counting definitions

- LERF reference views count image files under each scene's images directory.
- LERF evaluation views count valid frame_*.json files under label/<scene>.
- A LERF unique query is a distinct category string across evaluated views.
- A query-view pair is one distinct category in one evaluated view. The loader merges
  same-category polygons into one query mask and retains all category bounding boxes.
- LERF annotated object records count JSON objects, which are per-view LabelMe polygon
  records. Cross-view 3D instance deduplication is unavailable because the files have
  no persistent cross-view instance IDs. The group field is therefore not used as an
  instance identity.
- ScanNet valid points map original point-level labels to the current 19, 15, or 10
  class list, then exclude sigmoid(raw opacity) < 0.1 and labels outside that list.
  No prediction, support, or zero-feature condition changes the denominator.
- Expected retained Gaussians apply the configured support rule to the original count.
  Actual retained Gaussians are reported only when an exact paper-config audit artifact
  is present. Existing smoke and older strict artifacts are excluded.

## LERF-OVS results

| Scene | Reference views | Evaluation views | Unique queries | Query-view pairs | Annotated records | Gaussian primitives | Expected retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| figurines | 299 | 4 | 21 | 56 | 57 | 614510 | 307255 |
| ramen | 131 | 7 | 14 | 71 | 80 | 583990 | 291995 |
| teatime | 177 | 6 | 14 | 59 | 62 | 1964241 | 982121 |
| waldo_kitchen | 187 | 5 | 18 | 22 | 29 | 1670589 | 835295 |

OpenGaussian per-view JPG GT masks were not found in the current local scene tree.
LERF statistics therefore use the LabelMe protocol. The per-scene JSON records
the separate OpenGaussian mask counts as zero available locally, rather than
substituting LabelMe counts.

## ScanNet-v2 results

| Scene | Train views | Test views | Points | Gaussians | opacity < 0.1 | Valid 19 | Valid 15 | Valid 10 | Present 19 | Present 15 | Present 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scene0000_00 | 279 | 279 | 81369 | 81369 | 26023 | 40931 | 39981 | 27418 | 14 | 13 | 8 |
| scene0062_00 | 37 | 37 | 51610 | 51610 | 11921 | 34691 | 34691 | 31973 | 6 | 6 | 4 |
| scene0070_00 | 67 | 67 | 109380 | 109380 | 31001 | 60155 | 58526 | 39788 | 9 | 8 | 6 |
| scene0097_00 | 38 | 38 | 72007 | 72007 | 12498 | 51309 | 47956 | 38684 | 7 | 6 | 3 |
| scene0140_00 | 215 | 215 | 372941 | 372941 | 112629 | 220973 | 219270 | 214389 | 8 | 7 | 6 |
| scene0200_00 | 56 | 56 | 83291 | 83291 | 20441 | 55460 | 55460 | 49624 | 8 | 8 | 6 |
| scene0347_00 | 54 | 54 | 67984 | 67984 | 14110 | 41769 | 38424 | 26049 | 7 | 6 | 3 |
| scene0400_00 | 64 | 64 | 155959 | 155959 | 47405 | 74599 | 74599 | 72003 | 7 | 7 | 6 |
| scene0590_00 | 135 | 135 | 222957 | 222957 | 53498 | 137299 | 132610 | 115429 | 14 | 12 | 7 |
| scene0645_00 | 226 | 226 | 352477 | 352477 | 105101 | 202416 | 196827 | 173244 | 16 | 13 | 9 |

All ten ScanNet scenes have exact point order and xyz equality between points3d.ply,
the 30,000-iteration Gaussian PLY, and the semantic GT PLY. No scene triggered the
400,000-Gaussian support threshold. Raw instance aggregation files were absent, so
annotated object instances are N/A for all ten scenes.

## Consistency checks

- The Gaussian counts match the existing DARA implementation audit and
  reports/dara_paper_validation/dataset_inventory.txt.
- The current ten-scene inventory order places scene0140_00 fifth and
  scene0347_00 seventh. Local audit files do not contain enough figure/table
  metadata to confirm that scene0347_00 was the fifth scene displayed in the
  original manuscript, so that specific claim remains unverified.
- The current statistics use the local files under dataset/ and the class sets in
  utils/dara_scannet.py. No new feature or rendering output was used.

## Reuse

Run the following from the repository root after activating the CPU-capable DARA
environment:

~~~bash
python script/r2_6_scene_statistics.py --out reports/revision_r2_6
~~~

Generated files are lerf_scene_statistics.csv, scannet_scene_statistics.csv,
scene_statistics.json, scene_statistics.tex, and this report.
