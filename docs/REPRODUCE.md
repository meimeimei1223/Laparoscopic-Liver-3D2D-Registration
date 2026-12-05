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
 "zlreg_exe": "build/bin/zlreg.exe",
 "octave_exe": "<octave>/mingw64/bin/octave-cli.exe",
 "dataset_dir": "<folder with Code_v1p0 and Dataset_v1p0>"
}
```

## 1. Inputs (from the official download and `data_package/`)

```
A: python python/prepare_dataset.py --meshes data_package/meshes --patients echoPt1 echoPt2 echoPt3
B: python python/prepare_dataset.py --meshes data_package/meshes --patients echoPt4
B: python python/undistort_zones_lines.py --json data_package/hand --out <work>/export/hand_undistorted
B: python python/build_hand_input.py --undistorted <work>/export/hand_undistorted --set hand
B: python python/undistort_zones_lines.py --json <predictions>/raw --out <work>/export/raw_undistorted
B: python python/undistort_zones_lines.py --json <predictions>/auto --out <work>/export/auto_undistorted
B: python python/build_raw_input.py --undistorted <work>/export/raw_undistorted --set raw --base frames
B: python python/build_raw_input.py --undistorted <work>/export/auto_undistorted --set auto --base frames
```

`prepare_dataset.py` makes the frames from the official images (patient 3 halved with `cv2.INTER_AREA`) and rebuilds the reduced
liver models of patients 1, 3 and 4 from the official `Liver.stl` and `data_package/meshes/<patient>/rebuild.json`
(`python/rebuild_meshes.py`). The rebuild needs only Python and stops if an STL or a result differs from the paper's. To check the
rebuild on its own:

```
B: python python/rebuild_meshes.py --dataset <dataset_dir> --meshes data_package/meshes --out <folder>
```

| patient | official `Liver.stl` (md5) | rebuilt `liver.obj` (md5) |
|---|---|---|
| 1 | `fc17eb4020b355ebcb769ca807e59e10` | `51a7a9cd826728a8928ab8fad63d0a9f` |
| 3 | `46a7f75773d5d185284f3af7d8f32280` | `1464b463e26aadd73684b3eab2f8cf99` |
| 4 | `5874121143fb59e4ccef6cc7a216ecc1` | `6ab7bc6a7d4d301d5af3eef20b4ded03` |

(Patient 2 uses the dataset mesh as it is, re-written by Open3D: `model/liver.obj` md5 `1e5add0effdb3133bfdf708fdd4e33ca`.)

The hand annotation (`data_package/hand`) was drawn on the official distorted frames (patient 3 halved first);
`undistort_zones_lines.py --json` undistorts the zones and the line points. The rows with predicted labels need the outputs of the
zone and line models: `raw` (models trained on L3D-2K) and `auto` (fine-tuned on P2I-LReg, `models/finetune_p2i.py`). They are not
in the data package; `<predictions>` stands for the folder of these outputs, available from the authors on request together with
the trained weights (CC BY-NC 4.0). With the weights, the model outputs can be made instead:

```
B: python python/export_frames.py
A: python models/export_zones_lines.py --zone-weights zone_weights.pt --line-weights line_weights.pt --frames <work>/export/frames.csv --out <work>/export/raw
A: python models/export_zones_lines.py --zone-weights zone_p2i_weights.pt --line-weights line_p2i_weights.pt --frames <work>/export/frames.csv --out <work>/export/auto
B: python python/undistort_zones_lines.py --export <work>/export/raw --out <work>/export/raw_undistorted
B: python python/undistort_zones_lines.py --export <work>/export/auto --out <work>/export/auto_undistorted
```

With `--export`, `undistort_zones_lines.py` traces the line bands on the distorted image before undistorting them.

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

`configs/rows.json` lists the rows of the paper (input set, initial pose, arm, options, seed), except two comparison
configurations: zone-agnostic matching with both ridges and the falciform ligament, and the same configuration with silhouette
terms for both sides. Each row first computes the group
scale a_g of each frame group (`zlreg row ag`), then registers every frame (`zlreg row reg`). A V frame takes about 1.5 minutes on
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
B: python python/fem_meshes.py --pt3-mesh <the paper's mesh of patient 3, available on request>
B: python python/fem_rows.py --rows bcf_raw bcf_p2v5_s0 bcf_rawauto_raw bcf_rawauto_p2v5_s0 bcf_auto_raw bcf_auto_p2v5_s0
B: python python/tre_patients.py --rows bcf_raw bcf_p2v5_s0 bcf_rawauto_raw bcf_rawauto_p2v5_s0 bcf_auto_raw bcf_auto_p2v5_s0 --tag fem
```

Without the module these commands print a message and do nothing ([FEM.md](FEM.md)).
