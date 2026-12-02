# Data

Everything is read from or written to the work root. Nothing derived from the dataset is part of this repository.

## 1. The official dataset

Download DatasetEchoLiver from https://encov.ip.uca.fr/ab/code_and_datasets/datasets/llr_reg_evaluation_by_lus/index.php (Rabbani et
al., 2022, https://doi.org/10.1080/21681163.2021.1997642). The scripts read:

- `Dataset_v1p0/Dataset/Patient<N>/Lap Images/<name>.png` and `Lap Images/CameraParameters` (frames and camera parameters),
- `Dataset_v1p0/Dataset/Patient<N>/Preoperative Model/Liver.stl` and `Tumour.stl` (liver and tumour models),
- `Code_v1p0/Evaluation.m` and `Code_v1p0/stlTools` (the official evaluation, run unchanged by `python/tre_patients.py`, which
  also lets it read `Dataset_v1p0/Dataset`).

`configs/frames.json` lists the 46 frames of the paper by their names in `Lap Images`.

Use the download as it is for `dataset_dir`: `python/tre_patients.py` runs `Evaluation.m` with `Code_v1p0` on the Octave path, so an
extra file there (for example a `jsondecode.m` that shadows Octave's own) changes or breaks the run.

## 2. The data package (`data_package/`)

The folder [data_package/](../data_package/) holds only our own annotation files: the 2D annotation of the 46 frames, the 3D
annotation of the liver models, and the files that rebuild the paper's reduced liver meshes from the official STL. It holds no
image, mesh or other file made from the dataset's data, and it is released under the GNU GPL v3 (`data_package/LICENSE`); if you use
it, cite the dataset (Rabbani et al., 2022) as well. `data_package/MANIFEST.json` and `SHA256SUMS.txt` list every file.

| path in `data_package/` | content | origin |
|---|---|---|
| `meshes/<patient>/rebuild.json` (patients 1, 3, 4) | how to rebuild the reduced liver model of the registration from the official `Liver.stl`: for every vertex, the index of a vertex of the STL and an integer offset (units of 1e-8 mm), the triangles, the md5 of the STL and of the result; no coordinates | the paper's models were made by quadric decimation to 20,000 triangles with Open3D 0.19 on Ubuntu; Open3D on Windows gives other vertex positions, and the 3D annotation belongs to these vertices. Made with `python/rebuild_meshes.py --make` |
| `meshes/<patient>/labels.json` | 3D annotation of the reduced models: zone of every vertex (`labels_region`), rim and falciform paths and the falciform and gallbladder-bed vertices (vertex indices), the class labels and colours of the annotation tool | our annotation |
| `hand/<patient>__<frame>.json` | hand-drawn liver zones and lines of the 46 frames on the distorted frames: the files of the annotation tool (`zone_rle`, `mask_rle`, `lines`) | our annotation |

The outputs of the zone and line models on the 46 frames, which the rows with predicted labels need (raw: models trained on L3D-2K;
auto: fine-tuned on P2I-LReg), are not part of the data package: they are available on request together with the trained weights
(CC BY-NC 4.0, see the README). They come in the same form as the hand files, `raw/<patient>__<frame>.json` and
`auto/<patient>__<frame>.json`, written by `models/export_zones_lines.py` with the weights of the paper (CPU) and
`python/undistort_zones_lines.py --export --save-json` (lines traced on the distorted frame).

The 2D files code the 1920 x 1080 zone map in row order as `[value, count, value, count, ...]` (zones 0-5, 255 = not liver; the
mask: 1 = liver) and the lines as `{layer: {"absent", "lines"}}` with polylines in pixels of the distorted frame (layers `sil_R`,
`sil_L`, `lig`, `rim_R`, `rim_L`). `python/undistort_zones_lines.py --json` undistorts them (zones: nearest-neighbour remap; lines:
`cv2.undistortPoints`, rounded to 3 decimals).

Reduced liver meshes: `python/prepare_dataset.py` rebuilds them with `python/rebuild_meshes.py`. The vertices of the official
binary `Liver.stl` are its triangle corners in file order, merged when their coordinates are equal at 6 decimals (`'%.6f'`), in the
order of first appearance; a vertex has the coordinates `'%.6f'` of its first corner. Every coordinate of a reduced mesh is that
of its STL vertex plus the integer offset, written as the shortest plain decimal (integers only, the same bytes on every platform).
The rebuild stops if the md5 of the STL or of the result differs from:

| patient | official `Liver.stl` (md5) | rebuilt `liver.obj` (md5) |
|---|---|---|
| 1 | `fc17eb4020b355ebcb769ca807e59e10` | `51a7a9cd826728a8928ab8fad63d0a9f` (10,002 vertices) |
| 2 | `6d5cfd22f3e99c28e6de2dbdfc5cec56` | `1e5add0effdb3133bfdf708fdd4e33ca` (4,028 vertices; the dataset mesh re-written by Open3D 0.19, no rebuild file) |
| 3 | `46a7f75773d5d185284f3af7d8f32280` | `1464b463e26aadd73684b3eab2f8cf99` (9,986 vertices) |
| 4 | `5874121143fb59e4ccef6cc7a216ecc1` | `6ab7bc6a7d4d301d5af3eef20b4ded03` (9,992 vertices) |

Patient 3: the dataset's images are 3840 x 2160. Every step halves them to 1920 x 1080 with `cv2.resize(..., cv2.INTER_AREA)`
(`python/prepare_dataset.py`, `python/depth_export.py`, `python/export_frames.py`), and the intrinsics of
`Lap Images/CameraParameters` are scaled by 0.5 (fx, fy, cx, cy); the distortion coefficients k1, k2, k3, p1, p2 of the same file are
used as they are (they apply to normalised image coordinates). The paper's patient-3 `rgb.png` came from halved copies made with a
tool that was not recorded, so its pixels differ slightly from this one. The registration reads `rgb.png` only for overlay images
and for two silhouette options that the paper's rows do not use (the view border, `--sil3d-fov`, and the mask outline as input), so
the results are the same: a rerun of the 25 frames of patients 1, 3 and 4 of `hand_Vdom_raw` gave the paper's final poses.

## 3. Building the work root

The paper's files were made with two Python environments; using the same versions gives the same bytes. Their package lists are
`requirements/env_a.txt` and `requirements/env_b.txt`.

| environment | used for | versions |
|---|---|---|
| A | frames of patients 1-3, depth, zone and line model outputs | Python 3.10.18, torch 2.5.1+cu121, torchvision 0.20.1, opencv-python 4.13.0.92, numpy 2.2.6, pillow 12.1.1, open3d 0.19.0, depth_anything_3 (git 41736238), and `models/requirements.txt` |
| B | frames of patient 4 (re-undistorted later), conversion of the model outputs, all other steps | Python 3.12.10, opencv-python-headless 5.0.0.93, numpy 2.4.4, scipy 1.17.1, scikit-image 0.26.0, pillow 12.2.0 |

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

- `prepare_dataset.py` writes the input set `frames` (undistorted frames, `K.txt`, the reduced liver model rebuilt from the official
  STL, with its annotation), `stems/` (frame index to dataset name, used to name the STL files), `tumor/` and `models/`
  (full-resolution OBJ files). The patient-4 frames of the paper were re-undistorted later with OpenCV 5.0.0.
- The hand files of `data_package/` and the model outputs (`<predictions>`, on request) were made on the official distorted frames;
  `undistort_zones_lines.py --json` undistorts the zones and the line points. With the weights, the model outputs can be made again
  instead:
  `B: python python/export_frames.py`, then
  `A: python models/export_zones_lines.py --zone-weights zone_weights.pt --line-weights line_weights.pt --frames <work>/export/frames.csv --out <work>/export/raw`
  (`zone_p2i_weights.pt`, `line_p2i_weights.pt` and `--out <work>/export/auto` for auto), then
  `B: python python/undistort_zones_lines.py --export <work>/export/raw --out <work>/export/raw_undistorted`, which traces the line
  bands on the distorted image first.
- The depth (`python/depth_export.py`) is predicted on the official distorted frames too and then undistorted.
- The FEM rows (optional module, not published) need tetrahedral meshes, see [FEM.md](FEM.md); the paper's patient-3 mesh is not
  in the data package and is available on request.

The file formats are described in [FORMATS.md](FORMATS.md).
