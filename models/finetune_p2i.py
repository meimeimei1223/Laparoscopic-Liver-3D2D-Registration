"""Fine-tune the zone model or the line model on P2I-LReg.

This is the fine-tuning behind the automatic input used in the paper. It trains on a zone and line
annotation of P2I-LReg made by the authors. That annotation is not public, so this script shows
what was done but cannot be rerun without it.

Start: the L3D-2K models (zone_weights.pt and line_weights.pt, see README), loaded strictly.
Split: train 14 patients (269 frames), val 5 patients (58 frames). Patients p04 and p05 are not used.
Training: the settings of train_zone.py and train_line.py. DINOv3 ViT-S/16 (last 8 blocks trained)
+ pyramid decoder, 50 epochs, batch 4, AdamW (lr 3e-4, encoder 3e-5, weight decay 1e-4), cosine
schedule, gradient clipping 1.0, mixed precision on CUDA, the same augmentation, no flip.
- Zone: 0.5 CE + 0.5 soft Dice. The caudate, the padding and pixels moved in from outside the
  image are ignored. Data workers 2.
- Line: three sigmoid channels. silhouette = silhouette_right + silhouette_left;
  ridge = rim_right + rim_left; ligament. Each polyline is drawn open as a 13 px band in the
  512 x 896 frame, and is not cut by the zones. BCE with pos_weight 50. Data workers 8.
Validation runs once before fine-tuning (epoch 0, logged only) and after every epoch. best.pt is
the best of epochs 1-50:
- zone: macro IoU of zones 1-5, mean over the images of a patient, then over the patients;
- line: F1@10, mean over the 3 lines; for each line, 2PR/(P+R) from the mean R@10 and P@10
  against a 5 px band.
last.pt is the last epoch. The paper uses best.pt of seed 0.

    python finetune_p2i.py --task zone --images /path/to/P2I_LReg_dataset --anno /path/to/annotation \
        --start zone_weights.pt --out runs/p2i_zone_s0 --seed 0
    python finetune_p2i.py --task line --images /path/to/P2I_LReg_dataset --anno /path/to/annotation \
        --start line_weights.pt --out runs/p2i_line_s0 --seed 0

Layout:
- images: <images>/<case>/<frame>/rgb.png
- zones: <anno>/zones/<split>/<case>_<frame>.png, values 0-6 as in the L3D-2K zone labels
- lines: <anno>/lines/<split>/<case>_<frame>.json, a list "shapes" of {"label", "points"} in
  image pixels
<split> is train or val.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from train_line import GT_BAND, POS_WEIGHT, LineSet
from train_line import evaluate as evaluate_line
from train_zone import CAUDATE, CEDiceIgnore, ZoneSet, image_cms, read_label, summarize
from zoneline.common import read_rgb, seed_worker, set_seed
from zoneline.models import LINE_LABELS, build_line_model, build_zone_model
from zoneline.transforms import IGNORE, INPUT_SIZE, normalize

TRAIN = {"p01": 22, "p02": 20, "p03": 22, "p06": 25, "p07": 20, "p08": 9, "p09": 11, "p11": 24, "p12": 21,
         "p13": 21, "p15": 18, "p16": 18, "p18": 18, "p21": 20}
VAL = {"p10": 13, "p14": 7, "p17": 11, "p19": 14, "p20": 13}
ZONE_LABELS = ("background", "ventral right", "dorsal right", "dorsal central", "ventral left", "dorsal left")
LINE_MERGE = {"silhouette_right": "silhouette", "silhouette_left": "silhouette", "rim_right": "ridge",
              "rim_left": "ridge", "ligament": "ligament"}
BAND = 13
EPOCHS, BATCH, LR, ENC_LR, WEIGHT_DECAY, GRAD_CLIP = 50, 4, 3e-4, 3e-5, 1e-4, 1.0
WORKERS = {"zone": 2, "line": 8}


def case_of(stem: str) -> str:
    return stem.split("_")[0]


def image_of(images: Path, stem: str) -> Path:
    case, frame = stem.split("_")
    return Path(images) / case / frame / "rgb.png"


def list_frames(anno: Path) -> dict[str, list[str]]:
    """Frame names per split from the zone files; the line files must list the same frames."""
    fr = {}
    for split, want in (("train", TRAIN), ("val", VAL)):
        stems = sorted(p.stem for p in (anno / "zones" / split).glob("*.png"))
        if stems != sorted(p.stem for p in (anno / "lines" / split).glob("*.json")):
            raise SystemExit(f"zones/{split} and lines/{split} list different frames")
        got = {}
        for s in stems:
            got[case_of(s)] = got.get(case_of(s), 0) + 1
        if got != want:
            raise SystemExit(f"{split}: frames per patient {got}, expected {want}")
        fr[split] = stems
    return fr


class P2IZoneSet(ZoneSet):
    """ZoneSet of train_zone.py (same target and augmentation) with the P2I-LReg paths."""

    def __getitem__(self, i: int) -> dict:
        stem = self.stems[i]
        rgb = read_rgb(image_of(self.l3d, stem))
        label = read_label(self.labels / self.split / f"{stem}.png")
        assert label.min() >= 0 and label.max() <= CAUDATE and label.shape == rgb.shape[:2], stem
        label[label == CAUDATE] = IGNORE
        out = self.aug(image=rgb, mask=label)
        return {"image": torch.from_numpy(normalize(out["image"])).float(),
                "mask": torch.from_numpy(np.ascontiguousarray(out["mask"].astype(np.int64))), "stem": stem}


def p2i_line_bands(label_json: Path, hw: tuple[int, int], band_px: int) -> np.ndarray:
    """[H, W, 3] float {0, 1} in LINE_LABELS order: the merged polylines drawn open, band_px wide in
    the 512 x 896 frame. The zones are not read."""
    h, w = hw
    th = max(int(round(band_px * w / INPUT_SIZE[1])), 1)
    out = np.zeros((len(LINE_LABELS), h, w), np.uint8)
    d = json.loads(Path(label_json).read_text(encoding="utf-8"))
    for s in d.get("shapes", []):
        lab = LINE_MERGE.get(s.get("label"))
        if lab is None or len(s.get("points") or []) < 2:
            continue
        pts = np.rint(np.asarray(s["points"], float)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out[LINE_LABELS.index(lab)], [pts], isClosed=False, color=1, thickness=th, lineType=cv2.LINE_8)
    return out.transpose(1, 2, 0).astype(np.float32)


class P2ILineSet(LineSet):
    """LineSet of train_line.py (same geometry and augmentation) with the P2I-LReg paths and lines.
    Here self.l3d is the image root and each frame holds the folder of its line files."""

    def __getitem__(self, i: int) -> dict:
        e = self.frames[i]
        rgb = read_rgb(image_of(self.l3d, e["stem"]))
        lines = p2i_line_bands(e["lines"] / f"{e['stem']}.json", rgb.shape[:2], self.band_px)
        out = self.aug(image=rgb, lines=lines)
        y = (out["lines"] > 0.5).astype(np.float32).transpose(2, 0, 1)
        return {"image": torch.from_numpy(normalize(out["image"])).float(),
                "lines": torch.from_numpy(np.ascontiguousarray(y)).float(), "stem": e["stem"]}


class P2ILineEvalSet(Dataset):
    """The training band (IoU) and the 5 px band (R@10, P@10) of the same frame."""

    def __init__(self, images: Path, frames: list[dict]):
        self.a = P2ILineSet(images, frames, train=False, band_px=BAND)
        self.b = P2ILineSet(images, frames, train=False, band_px=GT_BAND)

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, i: int) -> dict:
        x, y = self.a[i], self.b[i]
        return {"image": x["image"], "lines": x["lines"], "gt5": y["lines"], "stem": x["stem"]}


@torch.no_grad()
def evaluate_zone(model, loader, device) -> dict:
    model.eval()
    cms, stems = [], []
    for b in loader:
        img, msk = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(img)
        cms.append(image_cms(logits.argmax(1), msk).cpu())
        stems += list(b["stem"])
    # summarize groups the frames by the first two words of a name, so each frame is passed as <case>_p2i
    return summarize(torch.cat(cms).numpy(), [f"{case_of(s)}_p2i" for s in stems])


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("zone", "line"))
    ap.add_argument("--images", required=True, type=Path, help="P2I-LReg images, <case>/<frame>/rgb.png")
    ap.add_argument("--anno", required=True, type=Path, help="annotation with zones/<split> and lines/<split>")
    ap.add_argument("--start", required=True, type=Path, help="zone_weights.pt or line_weights.pt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=None, help="default: zone 2, line 8")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.workers is None:
        args.workers = WORKERS[args.task]
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")

    set_seed(args.seed)
    device = torch.device(args.device)
    fr = list_frames(args.anno)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    if args.task == "zone":
        ds_train = P2IZoneSet(args.images, args.anno / "zones", "train", fr["train"], train=True, seed=args.seed)
        ds_val = P2IZoneSet(args.images, args.anno / "zones", "val", fr["val"], train=False)
    else:
        frames = {k: [{"stem": s, "lines": args.anno / "lines" / k} for s in v] for k, v in fr.items()}
        ds_train = P2ILineSet(args.images, frames["train"], train=True, seed=args.seed, band_px=BAND)
        ds_val = P2ILineEvalSet(args.images, frames["val"])
    train_loader = DataLoader(ds_train, batch_size=BATCH, shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.workers > 0, generator=gen,
                              worker_init_fn=seed_worker)
    val_loader = DataLoader(ds_val, batch_size=BATCH, shuffle=False, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)
    model = (build_zone_model() if args.task == "zone" else build_line_model()).to(device)
    enc = model.encoder.trainable_parameters()
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    if args.task == "zone":
        crit = CEDiceIgnore()
        loss_fn = lambda logits, b: crit(logits, b["mask"].to(device, non_blocking=True))
        evaluate = lambda: evaluate_zone(model, val_loader, device)
        select, labels = "val_macro_iou", list(ZONE_LABELS)
    else:
        pw = torch.tensor(POS_WEIGHT, device=device)
        loss_fn = lambda logits, b: F.binary_cross_entropy_with_logits(
            logits, b["lines"].to(device, non_blocking=True), pos_weight=pw)
        evaluate = lambda: evaluate_line(model, val_loader, device)
        select, labels = "F1_mean", list(LINE_LABELS)
    model.load_state_dict(torch.load(args.start, map_location="cpu", weights_only=True)["model"])

    optim = torch.optim.AdamW([{"params": rest, "lr": LR}, {"params": enc, "lr": ENC_LR}], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    amp = device.type == "cuda"
    scaler = GradScaler(enabled=amp)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"task": args.task, "seed": args.seed, "epochs": args.epochs, "batch": BATCH, "workers": args.workers,
              "lr": LR, "lr_encoder": ENC_LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "amp": amp,
              "start": {"file": args.start.name, "sha256": sha256(args.start)}, "select": select,
              "n_frames": {k: len(v) for k, v in fr.items()}, "device": str(device), "torch": torch.__version__}
    if args.task == "line":
        config.update(pos_weight=POS_WEIGHT, band_px=BAND, gt_band_px=GT_BAND, labels=labels)
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    def save(path: Path, ep: int, val: dict) -> None:
        torch.save({"epoch": ep, "val": val, "model": model.state_dict(), "labels": labels}, path)

    val0 = evaluate()
    history = [{"epoch": 0, "note": "before fine-tuning; not a candidate for best.pt", **val0}]
    (args.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"epoch 0 (start) val {select} {val0[select]:.4f}", flush=True)
    best, best_ep = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        losses, t0 = [], time.time()
        for b in train_loader:
            optim.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=amp):
                loss = loss_fn(model(b["image"].to(device, non_blocking=True)), b)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
            scaler.step(optim)
            scaler.update()
            losses.append(float(loss.detach()))
        sched.step()
        val = evaluate()
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "lr": [g["lr"] for g in optim.param_groups], **val,
                        "time_s": time.time() - t0})
        (args.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {ep}/{args.epochs} loss {np.mean(losses):.4f} val {select} {val[select]:.4f}", flush=True)
        if val[select] > best:
            best, best_ep = val[select], ep
            save(args.out / "best.pt", ep, val)
    save(args.out / "last.pt", args.epochs, history[-1])
    result = {"best_epoch": best_ep, "best": best, "epoch0": val0[select], "last": history[-1][select]}
    (args.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"best epoch {best_ep}  val {select} {best:.4f}  (epoch 0 {val0[select]:.4f}, last {history[-1][select]:.4f})")


if __name__ == "__main__":
    main()
