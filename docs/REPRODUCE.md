# Reproducing the rows of the paper

```
git clone https://github.com/meimeimei1223/Laparoscopic-Liver-3D2D-Registration.git
```

All steps run from the repository folder. Every script reads `configs/settings.json` (or `--settings <file>`), writes only inside
the work root and never overwrites an existing output. **A** and **B** are the two Python environments of
[DATA.md](DATA.md) (`requirements/env_a.txt`, `requirements/env_b.txt`).

`configs/settings.json`:

```
{
 "work_root": "<work root>",
 "p2reg_exe": "build/bin/p2reg.exe",
 "octave_exe": "<octave>/mingw64/bin/octave-cli.exe",
 "dataset_dir": "<folder with Code_v1p0 and Dataset_v1p0>"
}
```

## 1. Inputs (from the official download and the data package)

```
A: python python/prepare_dataset.py --pt3-1080p <package>/pt3_1080p --meshes <package>/meshes --patients echoPt1 echoPt2 echoPt3
B: python python/prepare_dataset.py --pt3-1080p <package>/pt3_1080p --meshes <package>/meshes --patients echoPt4
B: python python/build_hand_input.py --hand <package>/hand/undistorted --set hand
B: python python/export_frames.py
A: python models/export_zones_lines.py --zone-weights zone_weights.pt --line-weights line_weights.pt --frames <work>/export/frames.csv --out <work>/export/raw
A: python models/export_zones_lines.py --zone-weights zone_p2i_weights.pt --line-weights line_p2i_weights.pt --frames <work>/export/frames.csv --out <work>/export/auto
B: python python/undistort_zones_lines.py --export <work>/export/raw --out <work>/export/raw_undistorted
B: python python/undistort_zones_lines.py --export <work>/export/auto --out <work>/export/auto_undistorted
B: python python/build_raw_input.py --undistorted <work>/export/raw_undistorted --set raw --base frames
B: python python/build_raw_input.py --undistorted <work>/export/auto_undistorted --set auto --base frames
```

The zone and line models run on the official distorted frames (patient 3 halved first); `undistort_zones_lines.py` traces the
line bands on the distorted image and then undistorts the zones and the line points. `raw` uses the models trained on L3D-2K,
`auto` the models fine-tuned on P2I-LReg (`models/finetune_p2i.py`); the weights are available from the authors on request.
Without the weights, give the model outputs of the data package (`<package>/raw_export`, `<package>/auto_export`) to
`undistort_zones_lines.py --export`.

## 2. Depth (GPU, a few minutes per depth)

```
A: python python/depth_export.py --export --tag raw_metric --copy-to hand raw auto
A: python python/depth_export.py --export --tag p2v5_s0 --lora <ft_p2v5_s0_fold0_lora.pt> --copy-to hand raw auto
```

The depth is predicted on the official distorted image (patient 3 halved first) and then undistorted. `raw_metric` uses the original
weights of Depth Anything 3, `p2v5_s0` the LoRA weights of `models/finetune_depth_lora.py` (available from the authors on request).

## 3. Dominant-zone rules and initial poses (template rendering needs OpenGL 4.5)

```
B: python python/dom_rule.py --input hand
B: python python/dom_rule.py --input raw
B: python python/dom_rule.py --input auto
B: python python/init_poses.py --inputs hand raw auto
```

`dom_rule.py` gives every frame the line layers of the V arm from the zone with the most pixels: right ridge and falciform (`RF`) for
ventral right, dorsal right or dorsal central, left ridge and falciform (`LF`) for ventral left or dorsal left.

## 4. Registration

```
B: python python/register.py --rows hand_Vdom_raw raw_Vdom_raw auto_Vdom_raw hand_Vdom_p2v5_s0 raw_Vdom_p2v5_s0 auto_Vdom_p2v5_s0 ...
```

`configs/rows.json` lists every row of the paper (input set, initial pose, arm, options, seed). Each row first computes the group
scale a_g of each frame group (`p2reg row ag`), then registers every frame (`p2reg row reg`). A V frame takes about 1.5 minutes on
an RTX 4070; the V arm uses the GPU only for the line visibility, with results equal to the CPU path. The VdomSilDom rows add the
silhouette term on the side of the dominant zone; a frame without a silhouette line on that side, or whose line gives no point with
depth, runs without it (as the Vdom row) and its record lists the reason.

## 5. STL files and the per-patient TRE

```
B: python python/stl_export.py --rows hand_init raw_init auto_init hand_Vdom_raw raw_Vdom_raw auto_Vdom_raw ...
B: python python/tre_patients.py --rows hand_init raw_init auto_init hand_Vdom_raw raw_Vdom_raw auto_Vdom_raw ... --tag main
```

`<work root>/tre/main/PATIENTS.txt` gets one line per row and patient: `PATIENT <row> <patient> <TRE in mm> <IC>`, computed by the
dataset's `Evaluation.m` (unchanged) in GNU Octave.

## 6. FEM rows (optional, needs the unpublished FEM module)

```
B: python python/fem_meshes.py --pt3-mesh <mesh of patient 3>
B: python python/fem_rows.py --rows bcf_raw bcf_p2v5_s0 bcf_rawauto_raw bcf_rawauto_p2v5_s0 bcf_auto_raw bcf_auto_p2v5_s0
B: python python/tre_patients.py --rows bcf_raw bcf_p2v5_s0 bcf_rawauto_raw bcf_rawauto_p2v5_s0 bcf_auto_raw bcf_auto_p2v5_s0 --tag fem
```

Without the module these commands print a message and do nothing ([FEM.md](FEM.md)).
