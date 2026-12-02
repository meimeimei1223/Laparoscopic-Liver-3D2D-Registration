# Data package

Our own annotation files for the 46 frames and the 4 patients of the public DatasetEchoLiver dataset, used by the code of this
repository:

- `hand/<patient>__<frame>.json`: the hand-drawn 2D annotation of the 46 frames (liver zones and lines on the distorted frame), the
  files of the annotation tool;
- `meshes/<patient>/labels.json`: the 3D annotation of the reduced liver models (zone of every vertex, ridge and falciform paths);
- `meshes/<patient>/rebuild.json` (patients 1, 3, 4): the files that rebuild the reduced liver models from the official
  `Liver.stl` (vertex indices and integer offsets, no coordinates; `python/rebuild_meshes.py`).

No image, mesh or other file made from the dataset's data is included: the code makes everything else from the official download
([docs/DATA.md](../docs/DATA.md), [docs/REPRODUCE.md](../docs/REPRODUCE.md)). The outputs of our zone and line models, which the
rows with predicted labels need, are not included; they are available on request together with the trained weights.

`MANIFEST.json` and `SHA256SUMS.txt` list every file of this folder with its checksums.

## Licence

The files of this folder are released under the GNU General Public License v3 ([LICENSE](LICENSE)); the code of the repository is
under the MIT licence. If you use these files, please also cite the dataset:

Rabbani N, Calvet L, Espinel Y, Le Roy B, Ribeiro M, Buc E, Bartoli A (2022) A methodology and clinical dataset with ground-truth to
evaluate registration accuracy quantitatively in computer-assisted laparoscopic liver resection. Comput Methods Biomech Biomed Eng
Imaging Vis 10:441–450. https://doi.org/10.1080/21681163.2021.1997642

Dataset page: https://encov.ip.uca.fr/ab/code_and_datasets/datasets/llr_reg_evaluation_by_lus/index.php
