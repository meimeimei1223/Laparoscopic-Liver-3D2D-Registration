# zlreg

zlreg (zone and line registration): C++ application and scripts of the paper *3D–2D registration for laparoscopic liver resection using surface zone labels, anatomical
lines and monocular depth* (manuscript in preparation): registration of a preoperative liver model to a single laparoscopic frame
using liver zones, anatomical lines and monocular metric depth.

Repository: https://github.com/meimeimei1223/Laparoscopic-Liver-3D2D-Registration

The repository reproduces the rows of the paper on the public dataset of Rabbani et al.
(DatasetEchoLiver; see [Citation](#citation)):

- monocular metric depth of every frame (Depth Anything 3, DA3METRIC-LARGE),
- initial pose (template rendering and placement, `zlreg init`),
- registration: arm **S1** (zone term) and arm **V** (zone and 3D line terms on the visible parts),
- tumour STL of every frame and the official per-patient target registration error (TRE) with the dataset's own `Evaluation.m`,
- optionally, a BCF-FEM deformation after the V arm (FEM rows; needs a separate download, see [docs/FEM.md](docs/FEM.md)).

The same registration runs from the command line (`zlreg row ...`) and from the graphical interface (`zlreg gui`); both call the
same code with the same settings.

## Not included

- No file derived from the dataset. The scripts make the frames, intrinsics and models from the official download.
  [data_package/](data_package/) holds only our own annotation files: the 2D annotation of the 46 frames, the 3D annotation of the
  liver models, and the files that rebuild the paper's reduced liver meshes from the official STL (vertex indices and offsets, no
  coordinates). [docs/DATA.md](docs/DATA.md) gives the origin of every file.
- No model weights and no model outputs. [models/](models/) holds the training and prediction code of the zone and line models
  (trained on L3D-2K with our six-zone surface labels, Zenodo https://doi.org/10.5281/zenodo.24125640, and fine-tuned on
  P2I-LReg). The trained weights, and their outputs on the 46 frames that the rows with predicted labels (raw, auto) need, are
  available on request.
- No BCF-FEM code (it has no licence). The FEM rows need a module that is not published ([docs/FEM.md](docs/FEM.md)).
- No rows for two comparison configurations of the paper: zone-agnostic matching with both ridges and the falciform ligament, and
  the same configuration with silhouette terms for both sides. `configs/rows.json` lists all other rows of the paper.

## Requirements

- Windows 10 or 11 (x64), Visual Studio 2022 (MSVC 19.39 was used), CMake 3.16 or newer.
- An NVIDIA GPU with OpenGL 4.5 (template rendering; the V arm uses the GPU for line visibility, with results equal to the CPU path).
- OpenCV 4.13.0 (official Windows build), GLEW 2.2.0 and GLFW 3.4 (static libraries).
- Two Python environments, as used for the paper's files ([docs/DATA.md](docs/DATA.md)): A (Python 3.10, `requirements/env_a.txt`:
  torch, OpenCV 4.13, Open3D, the [depth_anything_3](https://github.com/ByteDance-Seed/depth-anything-3) package and the model
  requirements) and B (Python 3.12, `requirements/env_b.txt`: OpenCV 5.0, scikit-image, numpy, pillow).
- GNU Octave (11.3.0 was used) with the statistics package, for the TRE step.
- The dataset folder with `Code_v1p0` and `Dataset_v1p0`.

## Build

```
cmake -S cpp -B build -G "Visual Studio 17 2022" -A x64 -DZLREG_WORK_ROOT=<work root> -DZLREG_WIN_DEPS=<folder with includes/ and lib/ of GLEW and GLFW> -DOpenCV_DIR=<opencv>/build
cmake --build build --config Release --target zlreg
```

`build/bin/` then holds `zlreg.exe`, `p2_init.dll`, `p2_view.dll` and `opencv_world4130.dll`. The work root holds every input and
output; it can also be set at run time with the environment variable `ZLREG_WORK_ROOT`.

## Quick start

1. Copy `configs/settings.example.json` to `configs/settings.json` and fill in the paths.
2. Build the inputs in the work root: frames and rebuilt liver models (`python/prepare_dataset.py`) -> undistortion of the hand
   annotation in `data_package/` and of the model outputs (`python/undistort_zones_lines.py`) -> input layout
   (`python/build_hand_input.py`, `python/build_raw_input.py`); depth (`python/depth_export.py`) -> registration, as listed step by
   step in [docs/REPRODUCE.md](docs/REPRODUCE.md).
3. Graphical interface: `build/bin/zlreg.exe gui` (see [docs/GUI.md](docs/GUI.md)): from your own files (frame images, camera,
   model and its 3D annotation, 2D annotation, depth; `zlreg source`) or from the prepared work root, through the templates
   (`zlreg init`), the initial pose and the registration, button by button.
   Command line: the scripts in `python/` or `zlreg row ag|reg` directly.

## Layout

```
cpp/        C++ sources (zlreg.exe and its DLLs); cpp/third_party holds the vendored libraries
python/     the steps of the pipeline (dataset, inputs, depth, rules, initial pose, registration, STL, TRE, FEM)
requirements/  package lists of the two Python environments
octave/     the per-patient TRE driver around the official Evaluation.m
configs/    rows of the paper, C++ settings of the arms, example settings
docs/       data, formats, reproduction, GUI, FEM
models/     training and prediction code of the zone and line models
external/   place of the optional FEM module (git-ignored)
```

## Licence

The code of this repository is released under the MIT licence ([LICENSE](LICENSE)); the vendored third-party code keeps its own
licence ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Outputs of the automatic zone and line models and any model weights are
licensed under CC BY-NC 4.0, because their training data (L3D-2K, our six-zone surface labels for L3D-2K and P2I-LReg) are CC BY-NC.
The annotation files in [data_package/](data_package/) are released under the GNU GPL v3 ([data_package/LICENSE](data_package/LICENSE));
if you use them, cite the dataset (Rabbani et al., 2022, below) as well.

## Citation

The paper is in preparation; its reference will be added here.

If you use the dataset, please cite it as its authors ask:

Rabbani N, Calvet L, Espinel Y, Le Roy B, Ribeiro M, Buc E, Bartoli A (2022) A methodology and clinical dataset with ground-truth to
evaluate registration accuracy quantitatively in computer-assisted laparoscopic liver resection. Comput Methods Biomech Biomed Eng
Imaging Vis 10:441–450. https://doi.org/10.1080/21681163.2021.1997642

Dataset page: https://encov.ip.uca.fr/ab/code_and_datasets/datasets/llr_reg_evaluation_by_lus/index.php
