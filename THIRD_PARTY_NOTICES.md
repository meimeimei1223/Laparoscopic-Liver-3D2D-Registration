# Third-party notices

## Vendored in `cpp/third_party` (each keeps its own licence; the licence texts are in the folders or file headers)

| component | version | licence | where |
|---|---|---|---|
| Dear ImGui | 1.91.8 | MIT | `imgui/LICENSE.txt` |
| Eigen | 3.4.0 | MPL-2.0 (a few files BSD / Apache / LGPL, see the COPYING files) | `eigen/COPYING.*` |
| GLM | 1.1.0 | MIT (or the Happy Bunny licence) | `glm/copying.txt` |
| nanoflann | 1.5.4 | BSD-2-Clause | header of `nanoflann/nanoflann.hpp` |
| stb (stb_image, stb_image_write, stb_image_resize) | stb_image 2.06 | public domain or MIT | file headers |
| c-cmaes (N. Hansen) | 3.20.00.beta | Apache-2.0 or LGPL-2.1-or-later; used here under Apache-2.0 | `c-cmaes/upstream/LICENSE` |

## Needed to build or run, not included (download them yourself)

| component | version used | licence |
|---|---|---|
| OpenCV (official Windows build, opencv_world) | 4.13.0 | Apache-2.0 |
| GLEW (static) | 2.2.0 | BSD-3-Clause, MIT, Khronos |
| GLFW (static) | 3.4 | zlib |
| Depth Anything 3 code (depth_anything_3) | git 41736238 | Apache-2.0 |
| DA3METRIC-LARGE weights (Hugging Face depth-anything/DA3METRIC-LARGE) | commit 4010e39f | Apache-2.0 |
| PyTorch, torchvision | 2.5.1 / 0.20.1 (CUDA 12.1) | BSD-3-Clause |
| GNU Octave (external program for the TRE step) | 11.3.0 | GPL-3.0-or-later |
| DatasetEchoLiver code (`Evaluation.m`, `absor.m`, `intriangulation.m`, stlTools) | Code_v1p0 | the dataset's terms; used unchanged from the dataset folder |

## Optional FEM module (`external/fem`, not published; see docs/FEM.md)

| component | version used | licence |
|---|---|---|
| BCF-FEM (Yang et al.) | upstream main | no licence published: download it from https://github.com/zixinyang9109/BCF-FEM |
| geogram | 1.9 | BSD-3-Clause; the library contains TetGen (AGPL-3.0, non-commercial terms in its header) and Triangle (non-commercial) |
| Open3D (+ oneTBB) | 0.19.0 | MIT (oneTBB: Apache-2.0) |
