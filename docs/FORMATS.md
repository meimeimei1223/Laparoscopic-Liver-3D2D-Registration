# File formats

All paths are relative to the work root. Images are 1920 x 1080 for the dataset frames.

## Inputs of an input set (`inputs/<set>/`)

| file | content |
|---|---|
| `DatasetEchoLiver/<patient>/<frame>/rgb.png` | the frame (undistorted), 8-bit RGB |
| `DatasetEchoLiver/<patient>/<frame>/K.txt` | one line `fx fy cx cy W H` (pinhole intrinsics of the undistorted frame, pixels) |
| `DatasetEchoLiver/<patient>/<frame>/label_gt.png` | 8-bit liver zones: 0 anterior right, 1 anterior left, 2 posterior right, 3 posterior middle, 4 posterior left, 5 caudate; 255 = no zone. Values 6-254 stop the run. |
| `DatasetEchoLiver/<patient>/<frame>/mask.png` | 8-bit liver mask, 0 or 255 |
| `DatasetEchoLiver/<patient>/model/liver.obj` | liver model of the patient (CT, mm; 10,002 vertices, 20,000 triangles) |
| `DatasetEchoLiver/<patient>/model/labels.json` | 3D annotation of the model: zone of every vertex and the rim / falciform lines |
| `lines.json` | 2D lines of every frame, format `echoliver-rgb-lines` version 4: per frame the layers `sil_R`, `sil_L`, `lig`, `gb`, `rim_R`, `rim_L`, each with `absent` and `lines` (polylines in image pixels) |

The input set `frames` (made by `python/prepare_dataset.py`) holds the frames, `K.txt` and the models only; `hand` and `raw` add the
zones, masks and lines. The zone and line model outputs are in `export/out/<patient>/<frame>_*.png` (`models/README.md`).

Other inputs: `tumor/<patient>/tumor.obj` (tumour model, CT mm) and `stems/<patient>/frame_stems.txt` (one line per frame:
`<frame> <stem>`, the stem being the name of the frame in the dataset; the STL files are named after it).

## Files made by the pipeline

| file | made by | content |
|---|---|---|
| `depth/export/<tag>/<patient>/<frame>/depth_metric.bin` | `python/depth_export.py` | 16-byte header (`DEPT` as uint32 0x44455054, width, height, 0; little endian) then width x height float32 depth in metres, undistorted (0 = no depth) |
| `depth/distorted/<tag>/<patient>/<frame>/depth_metric.bin`, `depth/distorted/<tag>/inputs/echoPt3/<frame>_rgb_halved.png` | `python/depth_export.py` | the depth on the distorted image before the undistortion, and the halved patient-3 images the model read |
| `depth/<set>/<tag>/...` and `depth/<set>/MD5SUMS.txt` | `python/depth_export.py --copy-to` | byte copies per input set (p2reg writes a depth-mesh cache `depth_metric.bin.objcache` next to the file it reads) |
| `rules/dom_<set>.json` | `python/dom_rule.py` | per frame the dominant zone and the line layers of the V arm: `RF` if the zone with the most pixels is ventral right, dorsal right or dorsal central, `LF` if it is ventral left or dorsal left |
| `init/model/model_<patient>.bin`, `init/tpl/tpl_<patient>.bin` | `p2reg init model`, `render` | model file and the 14,742 rendered templates (binary) |
| `init/score/<set>/scores_<set>_<patient>_<frame>.bin` | `p2reg init score` | the score of every template in the frame |
| `init/poses/<set>/refinecand_<patient>_outline_poses.json` | `python/init_poses.py` | initial poses, format below |
| `reg/<row>/ag/ag_<group>.json` | `p2reg row ag` | group scale a_g = median of the a0 of the frames of the group |
| `reg/<row>/<arm folder>/s<seed>/<patient>/<frame>_pose.json` | `p2reg row reg` | final pose, format below |
| `reg/<row>/frame_<patient>_<frame>.json` | `p2reg row reg` | record of the run: settings, command, md5 of every input, per-run values (`sessions`), final values (`result`) and final pose; silhouette rows also `sil_side`, `sil_used` and, for a frame run without the silhouette term, `listed` with the reason |
| `stl/<row>/Patient<N>/<stem>.stl` | `python/stl_export.py` | tumour of the frame in camera space (binary STL, OpenGL axes as the dataset's evaluation expects) |

## Pose files (`classmatch-candidates`, version 1)

`frames[<frame>][0]` holds `R` (3 x 3) and `t` (3, mm) with `p_cam = R p_model + t` in the OpenCV camera frame (mm) and `p_model`
in CT mm. Final pose files also hold `similarity` (`sR`, `t` with the scale of the depth cloud), `sigma_total`, `a0`, `a_final`,
the arm and seed, and `init_poses` (path and md5 of the initial-pose file the run started from).
