# FEM rows (optional module, not published)

The FEM rows of the paper deform the liver after the V registration with BCF-FEM (Z. Yang et al., IEEE Transactions on Medical
Imaging, 2024, https://github.com/zixinyang9109/BCF-FEM) and export the tumour of the deformed liver. BCF-FEM is published without a
licence, so this repository contains neither its code nor our module around it. The module stays in the git-ignored folder
`external/fem`; when that folder is absent the application builds and runs without it, `python/fem_rows.py` and
`python/fem_meshes.py` only print a message, and the FEM commands are missing from `zlreg.exe`. This page describes the module and
its settings so that the FEM rows of the paper can be understood.

## What the module adds

- `zlreg bcf-fem`: the BCF-FEM solver, compiled from the upstream sources with the changes listed below.
- `zlreg mesh`: tetrahedral liver meshes. `decimate` reduces the registration model to 6,000 triangles (Open3D 0.19); `build` then
  tetrahedralises it with geogram 1.9 and its TetGen (constrained Delaunay with refinement, `--reduce 1.0 --quality 1.2
  --no-preprocess`, 8 threads); `fallback` copies a stored mesh after checking its md5 (patient 3, whose mesh was made earlier with
  geogram's random preprocessing step; it is not in the data package and is available on request).
- `zlreg bcfprep`: the solver inputs of a frame (the surface faces visible in the frame, the target points from the depth cloud of the
  registration) and the tumour following (barycentric coordinates of the tumour vertices in the rest mesh, applied to a deformed mesh).

## Changes to the BCF-FEM sources

The headers and sources `Common.h`, `downsamplePointCloud`, `ImageIO.h`, `Matrix3D` and `pts_tools` are used unchanged. The changed
files are `FEM3DD`, `ForceDrivenRegistration` and `run_registration`; the command line replaces the upstream demo program.

- Neighbour table (`Adjacency_Matrix`): upstream stores at most 10 neighbours per node without a bounds check, so a node with more
  neighbours overwrote the next row (which could give NaN). The table now has room for the largest neighbour count and skips
  self-neighbours of degenerate triangles; results are unchanged on meshes where no node has more than 10 neighbours.
- Closest point (`ClosestPointMP`): when no face distance is finite, face 0 is used instead of index -1 (a crash becomes a non-finite
  data term).
- Momentum: the Nesterov momentum vectors and the step counter are kept between calls of `solve()` and reset in `setup()`, so solving
  in several chunks gives the same states as one call; `solve()` also frees its per-call history.
- Output: both written meshes come from the final forces (upstream wrote the volumetric mesh from the last look-ahead point); the
  internal state is restored after writing.
- Intermediate states: with `--save-iters`, the solver runs in chunks up to each requested step count and writes the meshes of that
  state, then continues; the states equal those of an uninterrupted run.
- Inactive additions: an external gradient term (weight 0) and two accessors.
- Build only: Eigen include paths, `struct InputData` without `static`, `#include <direct.h>`; OpenMP is enabled (the only parallel
  loop computes independent face distances, so the thread count does not change the results).

Unchanged upstream behaviour: the OFF readers round coordinates down to 0.01; surface vertices are matched to volume nodes by exact
coordinates; positions are float, the solver is a double-precision Eigen `SimplicialLDLT`; there is no stopping rule, only a fixed
number of steps.

## Settings of the paper

- Solver: 200 steps; the result of a frame is the state after 200 steps. tau 1.0, beta 0.1, Poisson ratio 0.49, modulus 1,
  gamma 0.1, 5 regulariser iterations, Nesterov on, 8 threads.
- Inputs of a frame (`bcfprep prepare --conv-rule r5 --vis-faces 1 --gate-min 200`): the final pose of the V row, the tetrahedral
  mesh of the patient, the registration model; no view mask. The target points come from the depth cloud of the frame inside its
  liver region as it is (as the registration target: no closing and no hole fill of the mask); only the faces visible from the
  camera are matched to them; a frame needs at least 200 target points (no frame of the paper fell below).
- Tumour: `bcfprep follow` with the barycentric coordinates of the tumour vertices in the rest mesh, applied to the state after
  200 steps; `zlreg stl --deformed` writes its STL.
- Build: Visual Studio 2022 (MSVC 19.39), `/O2 /Ob2 /arch:AVX2 /openmp /MD`, C++17, Eigen 3.4.0, geogram 1.9 (with TetGen, whose
  own licence restricts use to non-commercial purposes) and Open3D 0.19.0.
  With the module in `external/fem`, CMake also needs `-DP2_OPEN3D_DIR=<open3d-devel-windows-amd64-0.19.0>` (the Open3D devel
  package; the default is `deps/open3d-devel-windows-amd64-0.19.0` in the repository folder).
