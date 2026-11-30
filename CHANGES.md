# Changes with respect to the paper's working code

- Dominant-zone rule (`python/dom_rule.py`): a frame whose widest zone is dorsal central gets the right ridge and the falciform
  ligament (`RF`), like ventral right and dorsal right. The working code that produced the paper's results gave such a frame all
  three lines (`RLF`). In the 3D models of all four patients the dorsal central zone borders the right ridge and hardly the left
  one. The outputs are identical: in all 46 frames of each of the paper's three input sets (hand, raw and auto) the widest zone is
  ventral right or ventral left, so the dorsal cases of the rule are never used and every rule file is the same frame by frame.
- Silhouette rows (`VdomSilDom`, `cpp/src/p2_row.cpp`): a frame whose silhouette line on the side of the widest zone gives no
  usable point, because there is no depth under it, runs without the silhouette term with the settings of the proposed method
  (`Vdom`) and is listed, like a frame without a silhouette line on that side. The working code stopped on such a frame, and the
  frame was run again separately with the same settings. The outputs are identical: the only such frame in the paper's rows is
  echoPt2/000019 of the two rows with labels predicted before fine-tuning. In the check of `raw_VdomSilDom_raw`, all 46 final
  poses equal those of the paper, this frame included.
- Patient 3 frames (`python/prepare_dataset.py`): `rgb.png` is made from the official 3840 x 2160 image halved with
  `cv2.resize(..., interpolation=cv2.INTER_AREA)`, the same rule as for the model inputs. The working code used halved copies made
  with a tool that was not recorded, so the pixels differ (by up to 28 of 255). No result reads them: the registration reads
  `rgb.png` only for overlay images and for two silhouette options that the paper's rows do not use. In a rerun of
  `hand_Vdom_raw` for all 25 frames of patients 1, 3 and 4 from the data package and the official download, all final poses equal
  those of the paper.
