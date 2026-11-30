# Zone and line models

This folder holds the code that trains and fine-tunes the two recognition models used for the automatic input of the registration, and the code that predicts their outputs.

- **Zone model**: background and five surface zones of the liver (ventral right, dorsal right, dorsal central, ventral left, dorsal left).
- **Line model**: the three lines of L3D-2K (silhouette, ligament, ridge).

Both models use the same network: a DINOv3 ViT-S/16 encoder followed by a pyramid decoder. Only the last 8 of the 12 transformer blocks and the final norm of the encoder are trained. Both models are trained on L3D-2K. For the paper, both were then also fine-tuned on P2I-LReg. The data of that fine-tuning are not public (see [Fine-tuning on P2I-LReg](#fine-tuning-on-p2i-lreg)).

## Files

| File | Content |
|---|---|
| `zoneline/models.py` | Encoder, decoder, model builders, weight loading |
| `zoneline/transforms.py` | Letterbox geometry, augmentation, normalization |
| `zoneline/common.py` | L3D-2K layout, image reading, seeding |
| `train_zone.py` | Training of the zone model |
| `train_line.py` | Training of the line model |
| `finetune_p2i.py` | Fine-tuning of both models on P2I-LReg (needs an annotation that is not public) |
| `export_zones_lines.py` | Prediction: zone map, lines, and the right/left split of the ridge and the silhouette |
| `requirements.txt` | Package versions used |
| `LICENSE` | MIT |

## Requirements

You need Python 3.10 and the packages in `requirements.txt`.

The DINOv3 backbone, `facebook/dinov3-vits16-pretrain-lvd1689m`, is downloaded from Hugging Face. To get access, accept the DINOv3 license on the model page and log in to Hugging Face.

## Data

### L3D-2K images and lines

Get the L3D-2K images and line labels from the L3D-2K distribution site, which is linked from the README of https://github.com/cuiruize/D2GPLand-Plus. Arrange them as follows:

```
L3D-2K/
  train/images/<name>.jpg   train/labels/<name>.json
  val/images/<name>.jpg     val/labels/<name>.json
  test/images/<name>.jpg    test/labels/<name>.json
```

- These folders define the official split: train 1,532, val 230 and test 238 images.
- Training uses train and val only.

L3D-2K: Cui R, Si W, Li Z, Wang K, Pei J, Heng P-A, Qin J. Depth-induced prompt learning for laparoscopic liver landmark detection. Med Image Anal 109:103940, 2026. doi:10.1016/j.media.2026.103940

### Zone labels

The zone labels are needed only for the zone model.

1. Download `zone_labels.json` and `rle_tools.py` from Zenodo: https://doi.org/10.5281/zenodo.24125640 (CC BY-NC 4.0).
2. Convert them to PNG label maps:

   ```
   python rle_tools.py to-png zone_labels.json /path/to/zone_labels
   ```

The conversion writes `/path/to/zone_labels/<split>/<name>.png` (8-bit), which is the layout `train_zone.py` reads. The pixel values are:

| Value | Meaning |
|---|---|
| 0 | background |
| 1 | ventral right |
| 2 | dorsal right |
| 3 | dorsal central |
| 4 | ventral left |
| 5 | dorsal left |
| 6 | caudate lobe (ignored in training) |

The zone weights below were trained on this version of the labels.

## Training

```
python train_zone.py --l3d /path/to/L3D-2K --labels /path/to/zone_labels --out runs/zone_s0 --seed 0
python train_line.py --l3d /path/to/L3D-2K --out runs/line_s0 --seed 0
```

A GPU is needed in practice.

### Settings shared by both models

- **Input**: 512 × 896. Each image is resized so that its long side is 896, then padded.
- **Optimization**: batch 4, 50 epochs, AdamW, cosine schedule.
  - Learning rate 3e-4 for the decoder and 3e-5 for the trained encoder blocks.
  - Weight decay 1e-4, gradient clipping 1.0.
  - Mixed precision on CUDA.
- **Augmentation**:
  - random crop
  - affine with probability 0.5: shift ±5%, scale 0.85 to 1.15, rotation ±12°
  - color jitter with probability 0.4
  - Gaussian blur with probability 0.15
  - no flip

### Zone model

- **Loss**: 0.5 cross-entropy + 0.5 soft Dice over zones 1 to 5.
- **Ignored pixels**: the caudate lobe, the padding, and the pixels moved in from outside the image.
- **Data workers**: 2.
- **Output**: `best.pt` is the epoch with the highest validation macro IoU over zones 1 to 5 (averaged per image, then per patient).
- **Weights used**: `best.pt` of seed 0 (epoch 15).

### Line model

- **Target**: each polyline drawn as an open band, 13 px wide in the 512 × 896 frame.
- **Loss**: binary cross-entropy with pos_weight 50.
- **Data workers**: 8.
- **Output**: `last.pt` after epoch 50. The validation scores (R@10 and P@10 against a 5 px band) are only logged.
- **Weights used**: `last.pt` of seed 0.

## Fine-tuning on P2I-LReg

For the paper, the zone model and the line model above were also fine-tuned on frames of P2I-LReg. `finetune_p2i.py` is the code of that fine-tuning.

**This fine-tuning cannot be rerun from public data.** It trains on a zone and line annotation of the P2I-LReg frames made by the authors, and that annotation is not public. The script is given to show what was done.

### Data

- **Images**: P2I-LReg (Zhou et al., below), distributed on Kaggle as "P2I-LReg". The script reads `<images>/<case>/<frame>/rgb.png`, which is the official `Liver_regis/<NN>/real/labels/frame_<k>_json/img.png` under another name:
  - `<case>` is `p<NN>`.
  - `<frame>` is the position of `k` among the frames of that patient in numeric order, as 6 digits (`000000` is the smallest `k`).
  - The pixels are unchanged.
- **Annotation (not public)**:
  - `<anno>/zones/<split>/<case>_<frame>.png`: values as in the zone labels above.
  - `<anno>/lines/<split>/<case>_<frame>.json`: polylines labelled `silhouette_right`, `silhouette_left`, `rim_right`, `rim_left` and `ligament`, in image pixels.
- **Split**: train 14 patients (269 frames) and validation 5 patients (58 frames), listed in the script. Patients p04 and p05 are not used, because they are the same patients as two of the evaluation cases.

P2I-LReg: Zhou J, Gao B, Wang K, Pei J, Heng P-A, Qin J. Landmark-free preoperative-to-intraoperative registration in laparoscopic liver resection. IEEE Trans Med Imaging 44(11):4350–4362, 2025. doi:10.1109/TMI.2025.3574198

### Settings

The settings of `train_zone.py` and `train_line.py` (input, optimization, augmentation, loss, data workers), with these differences:

- **Start**: the L3D-2K weights (`zone_weights.pt`, `line_weights.pt`), loaded strictly. 50 epochs from there.
- **Line target**:
  - silhouette = `silhouette_right` + `silhouette_left`;
  - ridge = `rim_right` + `rim_left`;
  - ligament.

  Each polyline is drawn as an open band, 13 px wide in the 512 × 896 frame. It is not cut by the zones.
- **Validation**: once before fine-tuning (epoch 0, only logged), then after every epoch.
- **Output**: `best.pt` is the best of epochs 1 to 50, and `last.pt` is the last epoch.
  - Zone: the highest validation macro IoU over zones 1 to 5 (averaged per image, then per patient).
  - Line: the highest validation F1@10. For each line, F1 = 2PR/(P+R), where R and P are the mean R@10 and P@10 against a 5 px band; then the mean over the three lines.
- **Weights used**: `best.pt` of seed 0 (zone epoch 5, line epoch 26). They are not distributed; they are available from the authors on request (see [Weights](#weights)).

```
python finetune_p2i.py --task zone --images /path/to/P2I_LReg_dataset --anno /path/to/annotation --start zone_weights.pt --out runs/p2i_zone_s0 --seed 0
python finetune_p2i.py --task line --images /path/to/P2I_LReg_dataset --anno /path/to/annotation --start line_weights.pt --out runs/p2i_line_s0 --seed 0
```

## Prediction

List the frames in a CSV file:

```
case,frame,image
patient1,000000,/path/to/frame.png
```

Then run:

```
python export_zones_lines.py --zone-weights zone_weights.pt --line-weights line_weights.pt --frames frames.csv --out out
```

For each frame, the script writes 8-bit PNG files to `out/<case>/`, at the resolution of the input image:

| File | Content |
|---|---|
| `<frame>_zone.png` | Zone map: 0 ventral right, 1 ventral left, 2 dorsal right, 3 dorsal central, 4 dorsal left, 255 background. **This numbering differs from the label files.** |
| `<frame>_mask.png` | 255 where the zone map is not background |
| `<frame>_ridge.png`, `<frame>_sil.png`, `<frame>_lig.png` | 255 where the line probability is above 0.5 |
| `<frame>_rim_R.png`, `<frame>_rim_L.png` | The ridge split into right and left |
| `<frame>_sil_R.png`, `<frame>_sil_L.png` | The silhouette split into right and left |

- **Right/left split**: each line pixel takes the side of the zone at that pixel, or of the nearest zone pixel when that pixel is background. Right means ventral right, dorsal right and dorsal central.
- **Empty zone map**: the four right/left files are not written.

The script also writes `manifest.json` and `SHA256SUMS.txt`. The default device is the CPU (float32).

## Weights

The trained weights are not distributed; they are available from the authors on request. Each weight file holds only the state dict (`model`) and the class or line names (`labels`), and can be loaded with `torch.load(..., weights_only=True)`.

| Model | File | Epoch | SHA-256 |
|---|---|---|---|
| Zone | `zone_weights.pt` | 15 | `2b6644abfd35c787bdf2da5a392d6d84763f48c93896bae6d3ebfbf776a0c7e1` |
| Line | `line_weights.pt` | 50 | `49b90b0e206c644f4d77ba46196672db659b136e9b1737500c4c0699e517d853` |
| Zone, fine-tuned on P2I-LReg | `zone_p2i_weights.pt` | 5 | `a723c4c5092957a465a4f31af361271002e207fbd8dbeec37f9c737aa17f426d` |
| Line, fine-tuned on P2I-LReg | `line_p2i_weights.pt` | 26 | `e5d9afcfe9f49151df670c6c6e7cb5f871407d139ef166879fa557f60e7d4124` |

The epochs of the fine-tuned weights count from the start of the fine-tuning.

The weight files contain the DINOv3 encoder. They are therefore provided with a copy of the DINOv3 license and its notice.

## Reproducibility

These results hold with the package versions in `requirements.txt`:

- **Prediction**: `export_zones_lines.py` on the CPU, with the weights above, on the 46 distorted frames listed by `python/export_frames.py`, gives the model outputs of the paper byte for byte (414 PNG files for each of the two weight sets). `python/undistort_zones_lines.py` then gives the zones and masks of the paper's automatic inputs byte for byte, and the same lines.
- **Training**: the training scripts were checked against the original training code. For the first two iterations on the CPU, the losses and the parameters were identical.
- **Fine-tuning**: `finetune_p2i.py` was checked against the original fine-tuning code on the CPU. These were identical:
  - the input and target tensors of all 58 validation frames and of the first 24 augmented training samples;
  - the validation scores computed from the same predictions.

Retraining, also on a GPU, does not give bit-identical weights. The weights available on request are the ones used in the paper.

## License

- **Code**: MIT (`LICENSE`).
- **DINOv3 weights**: their own license.
- **L3D-2K and the zone labels**: CC BY-NC 4.0.
