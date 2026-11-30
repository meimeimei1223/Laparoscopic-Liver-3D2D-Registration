# p2reg

C++ application and scripts of the paper *<paper title>* (<authors>, <journal>, <year>): registration of a preoperative
liver model to a single laparoscopic frame using liver zones, anatomical lines and monocular metric depth.

Repository: https://github.com/meimeimei1223/Laparoscopic-Liver-3D2D-Registration

The repository reproduces the rows of the paper on the public DatasetEchoLiver dataset:

- monocular metric depth of every frame (Depth Anything 3, DA3METRIC-LARGE),
- initial pose (template rendering and placement, `p2reg init`),
- registration: arm **S1** (zone term) and arm **V** (zone and 3D line terms on the visible parts),
- tumour STL of every frame and the official per-patient target registration error (TRE) with the dataset's own `Evaluation.m`,
- optionally, a BCF-FEM deformation after the V arm (FEM rows; needs a separate download, see [docs/FEM.md](docs/FEM.md)).

The same registration runs from the command line (`p2reg row ...`) and from the graphical interface (`p2reg gui`); both call the
same code with the same settings.

## Not included

- No file derived from the dataset. The scripts rebuild the frames, intrinsics and models from the official download; the few files
  that cannot be rebuilt (patient-3 frames at 1920 x 1080, the reduced liver meshes with our 3D annotation, the hand-drawn labels)
  form a data package that is shared once the dataset authors agree. [docs/DATA.md](docs/DATA.md) gives the origin of every file.
- No model weights. [models/](models/) holds the training and prediction code of the zone and line models (trained on L3D-2K and the
  zone labels of <paper 1>, Zenodo https://doi.org/10.5281/zenodo.24125640); the trained weights are available on request.
- No BCF-FEM code (it has no licence). The FEM rows need a module that is not published ([docs/FEM.md](docs/FEM.md)).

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
cmake -S cpp -B build -G "Visual Studio 17 2022" -A x64 -DP2_WORK_ROOT=<work root> -DP2_WIN_DEPS=<folder with includes/ and lib/ of GLEW and GLFW> -DOpenCV_DIR=<opencv>/build
cmake --build build --config Release --target p2reg
```

`build/bin/` then holds `p2reg.exe`, `p2_init.dll`, `p2_view.dll` and `opencv_world4130.dll`. The work root holds every input and
output; it can also be set at run time with the environment variable `P2_WORK_ROOT`.

## Quick start

1. Copy `configs/settings.example.json` to `configs/settings.json` and fill in the paths.
2. Build the inputs in the work root: distorted images -> zone and line models (`models/export_zones_lines.py`) -> undistortion
   (`python/undistort_zones_lines.py`) -> input layout (`python/build_raw_input.py`); depth (`python/depth_export.py`) -> registration,
   as listed step by step in [docs/REPRODUCE.md](docs/REPRODUCE.md).
3. Graphical interface: `build/bin/p2reg.exe gui` (see [docs/GUI.md](docs/GUI.md)).
   Command line: the scripts in `python/` or `p2reg row ag|reg` directly.

## Layout

```
cpp/        C++ sources (p2reg.exe and its DLLs); cpp/third_party holds the vendored libraries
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
licensed under CC BY-NC 4.0, because the training data (L3D-2K and the zone labels of <paper 1>) are CC BY-NC.

## Citation

<paper citation>. Please also cite the DatasetEchoLiver dataset: <dataset citation>.
