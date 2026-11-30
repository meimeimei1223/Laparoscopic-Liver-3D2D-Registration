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

## 2. The data package

Some files of the paper cannot be rebuilt from the download. They form a data package, shared once the dataset authors agree:

| path in the package | content | origin |
|---|---|---|
| `pt3_1080p/<name>.png` | the 9 frames of patient 3 at 1920 x 1080 (8-bit RGB PNG), still distorted, for the `rgb.png` of the input sets | the official 3840 x 2160 images downscaled by half to 1920 x 1080; the resizing tool was not recorded, so these pixels cannot be regenerated and the 9 frames are provided here (see the note below) |
| `meshes/<patient>/liver.obj` (patients 1, 3, 4) | the reduced liver models of the registration (10,002, 9,986 and 9,992 vertices) | quadric decimation to 20,000 triangles with Open3D 0.19, run on Ubuntu; Open3D on Windows gives the same vertex counts but other vertex positions |
| `meshes/<patient>/labels.json` | 3D annotation of the reduced models: zone of every vertex, rim and falciform lines | our annotation |
| `hand/undistorted/<patient>__<frame>_label_undist.png`, `_lines_undist.json` | hand-drawn liver zones and lines of the 46 frames, on the undistorted frames (`hand/distorted/`: the files of the annotation tool) | our annotation |
| `raw_export/<patient>/<frame>_*.png`, `auto_export/<patient>/<frame>_*.png` | outputs of the zone and line models on the 46 distorted frames (raw: trained on L3D-2K; auto: fine-tuned on P2I-LReg) | `models/export_zones_lines.py` with the weights of the paper (CPU); for users without the weights |

Patient 3: the dataset's images are 3840 x 2160. The paper used the 9 frames downscaled by half to 1920 x 1080 (`pt3_1080p`). The
intrinsics of `Lap Images/CameraParameters` are scaled by 0.5 for them (fx, fy, cx, cy); the distortion coefficients k1, k2, k3, p1, p2
of the same file are used as they are (they apply to normalised image coordinates). `prepare_dataset.py` undistorts the 1920 x 1080
frames with this halved matrix and these coefficients, like the frames of the other patients. The models (depth, zones and lines)
do not read these files: they read the official 3840 x 2160 image halved with `cv2.resize(..., cv2.INTER_AREA)`
(`python/depth_export.py`, `python/export_frames.py`), which the scripts make themselves.

## 3. Building the work root

The paper's files were made with two Python environments; using the same versions gives the same bytes. Their package lists are
`requirements/env_a.txt` and `requirements/env_b.txt`.

| environment | used for | versions |
|---|---|---|
| A | frames of patients 1-3, depth, zone and line model outputs | Python 3.10.18, torch 2.5.1+cu121, torchvision 0.20.1, opencv-python 4.13.0.92, numpy 2.2.6, pillow 12.1.1, open3d 0.19.0, depth_anything_3 (git 41736238), and `models/requirements.txt` |
| B | frames of patient 4 (re-undistorted later), conversion of the model outputs, all other steps | Python 3.12.10, opencv-python-headless 5.0.0.93, numpy 2.4.4, scipy 1.17.1, scikit-image 0.26.0, pillow 12.2.0 |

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

- `prepare_dataset.py` writes the input set `frames` (undistorted frames, `K.txt`, the reduced liver model with its annotation),
  `stems/` (frame index to dataset name, used to name the STL files), `tumor/` and `models/` (full-resolution OBJ files).
  The patient-4 frames of the paper were re-undistorted later with OpenCV 5.0.0.
- The zone and line models run on the official distorted frames of all four patients; `undistort_zones_lines.py` traces the line
  bands on the distorted image and undistorts the zones and the line points. Without the weights, use `<package>/raw_export` and
  `<package>/auto_export` as `--export`.
- The depth (`python/depth_export.py`) is predicted on the official distorted frames too and then undistorted.
- The FEM rows (optional module, not published) need tetrahedral meshes, see [FEM.md](FEM.md).

The file formats are described in [FORMATS.md](FORMATS.md).
