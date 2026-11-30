"""Fine-tune the depth model: Depth Anything 3 (depth-anything/DA3METRIC-LARGE) with LoRA on the backbone and a frozen
depth head, supervised by dense depth ground truth.

This is the code of the fine-tuned depth model of the paper (seed 0), with only the settings of that run:
- Data: P2I-LReg frames with depth rendered from the registered CT liver model (this ground truth is not public).
  configs/depth_ft_split.json lists the frames, the fold of every case, the validation fold (0) and the two cases removed
  from training and validation; configs/depth_ft_exclude_ids.json lists 21 more frames that are removed.
- Input: the RGB image resized so that its longer side is 504 px (each side rounded to the nearest multiple of 14),
  ImageNet normalisation, no augmentation, one frame per step.
- Ground truth: depth.npy resized to the input size (nearest neighbour); pixels with depth > 0, eroded by 1 px, are used.
- LoRA: rank 8, alpha 16, on every attn.qkv and attn.proj layer of the backbone (48 layers); the head is frozen.
- Loss per frame, with g = log(pred) - log(gt) on the used pixels:
    10 * sqrt(mean(g^2) - 0.85 * mean(g)^2)                     SILog, lambda 0.85
  + 0.5 * (log median(pred) - log median(gt))^2                 scale of the ground truth
  + 0.5 * gradient loss of log depth (|dx|, |dy| differences, 3 scales, 2x average pooling between scales)
- AdamW (lr 1e-5, weight decay 1e-4), gradient clipping 1.0, no schedule, at most 12 epochs, random frame order per epoch.
- Validation after every epoch: SILog after per-image median scaling, sqrt(mean(d^2) - 0.85 * mean(d)^2), averaged over
  the validation frames. An epoch is chosen when its SILog is below the best so far (starting from the original model)
  by more than 1e-6 and the spread of its log depth is at most 1.25 times that of the original head (always 1 here,
  because the head is frozen). Training stops after 4 epochs without a chosen epoch. Only the LoRA weights of the
  chosen epoch are saved.

Data layout: <data-root>/p<NN>/<NNNNNN>/rgb.png and depth.npy (float32, 0 = no ground truth), where p<NN>_<NNNNNN> is an
image id of the split file.
Output in --out (must be empty or absent): train.log (the printed log), result.json (settings and the scores of every
epoch) and lora.pt (the LoRA weights of the chosen epoch, keys of the backbone state dict that contain 'lora_').
Needs: torch, torchvision, opencv-python, numpy, pillow and the depth_anything_3 package
(https://github.com/ByteDance-Seed/depth-anything-3, commit 41736238 for the paper); the weights of
depth-anything/DA3METRIC-LARGE (commit 4010e39f, --revision) are downloaded from Hugging Face on first use. A GPU is
needed in practice.

    python models/finetune_depth_lora.py --data-root /path/to/dataset --out runs/depth_s0 --seed 0
"""
import argparse
import copy
import json
import math
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tvt
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(REPO, "configs", "depth_ft_split.json")
EXCLUDE_IDS = os.path.join(REPO, "configs", "depth_ft_exclude_ids.json")

MODEL_ID = "depth-anything/DA3METRIC-LARGE"
REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"   # Hugging Face commit of the weights used for the paper
RES = 504
LORA_RANK, LORA_ALPHA = 8, 16
EPOCHS, PATIENCE = 12, 4
LR, WEIGHT_DECAY, CLIP = 1e-5, 1e-4, 1.0
SILOG_LAM, GT_SCALE_W, GRAD_W = 0.85, 0.5, 0.5
MAX_INFLATE = 1.25

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
NORM = tvt.Normalize(MEAN.flatten().tolist(), STD.flatten().tolist())

LOG_PATH = None


def log(*a):
    print(*a, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, "a", encoding="utf-8", newline="\n") as f:
            print(*a, file=f)


# ------------------------------------------------------------------ input and ground truth
def preprocess(path, res=RES):
    """Longer side res px, each side rounded to the nearest multiple of 14 (ties up, as DA3's own resize)."""
    pil = Image.open(path).convert("RGB")
    w, h = pil.size; s = res/max(w, h)
    nw, nh = round(w*s), round(h*s)
    a = cv2.resize(np.asarray(pil), (nw, nh),
                   interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    r = lambda v: max(14, (v//14)*14 + (14 if v % 14 >= 7 else 0))
    nw2, nh2 = r(nw), r(nh)
    if (nw2, nh2) != (nw, nh):
        a = cv2.resize(a, (nw2, nh2),
                       interpolation=cv2.INTER_CUBIC if (nw2 > nw or nh2 > nh) else cv2.INTER_AREA)
    return NORM(tvt.ToTensor()(a))     # [3,H,W] float32


def load_gt(depth_path, H, W, erode=1):
    """depth.npy at the processing size (H,W): nearest neighbour for depth and validity (an averaging resize would mix
    the background zeros into the depth), then the valid mask is eroded by 1 px."""
    d = np.load(depth_path).astype(np.float32)
    dr = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
    v = (dr > 0).astype(np.uint8)
    if erode > 0:
        k = np.ones((2*erode+1, 2*erode+1), np.uint8)
        v = cv2.erode(v, k, iterations=1)
    dr = dr * v
    return torch.from_numpy(dr)[None, None], torch.from_numpy(v.astype(np.float32))[None, None]


# ------------------------------------------------------------------ model
def backbone_feats(m, x):
    with torch.no_grad():
        feats, _ = m.model.backbone(x, cam_token=None, export_feat_layers=[],
                                    ref_view_strategy="saddle_balanced")
    return feats


def head_depth(head, feats, H, W):
    return head(feats, H, W, patch_start_idx=0)["depth"]           # [1,1,H,W]


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__(); self.base = base
        for p in self.base.parameters(): p.requires_grad_(False)
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


def inject_lora(backbone, r=8, alpha=16, dev="cuda"):
    tgt = [n for n, mod in backbone.named_modules()
           if isinstance(mod, nn.Linear) and (n.endswith("attn.qkv") or n.endswith("attn.proj"))]
    for name in tgt:
        parent = backbone; *path, last = name.split(".")
        for p in path: parent = getattr(parent, p)
        setattr(parent, last, LoRALinear(getattr(parent, last), r, alpha).to(dev))
    return tgt


# ------------------------------------------------------------------ losses
def masked_mean(t, m):
    return (t*m).sum() / m.sum().clamp_min(1.0)


def masked_std(t, m, eps=1e-6):
    mu = masked_mean(t, m)
    return (masked_mean((t-mu)**2, m) + eps).sqrt()


def silog_loss(lp, lg, valid, lam=0.85, alpha=10.0):
    """SILog. lp/lg: log depth [1,1,H,W], valid 0/1. Returns (loss, raw SILog in log units)."""
    g = (lp - lg)[valid > 0.5]
    if g.numel() < 16:
        return None, None
    d = (g*g).mean() - lam*(g.mean()**2)
    d = d.clamp_min(1e-12)
    return alpha*torch.sqrt(d), torch.sqrt(d)


def gt_scale_loss(pred, gt, valid):
    """Squared log ratio of the medians of prediction and ground truth (the only scale-dependent term)."""
    v = valid > 0.5
    if v.sum() < 64:
        return None
    return (torch.log(pred[v].median().clamp_min(1e-9))
            - torch.log(gt[v].median().clamp_min(1e-9)))**2


def grad_match_loss(lv, lb, m, scales=3):
    """|d log pred - d log gt| in x and y, over 3 scales."""
    tot = 0.0
    a, b, mm = lv, lb, m
    for s in range(scales):
        dx = (a[:, :, :, 1:] - a[:, :, :, :-1]) - (b[:, :, :, 1:] - b[:, :, :, :-1])
        dy = (a[:, :, 1:, :] - a[:, :, :-1, :]) - (b[:, :, 1:, :] - b[:, :, :-1, :])
        mx, my = mm[:, :, :, 1:]*mm[:, :, :, :-1], mm[:, :, 1:, :]*mm[:, :, :-1, :]
        tot = tot + masked_mean(dx.abs(), mx) + masked_mean(dy.abs(), my)
        if s < scales-1:
            a, b, mm = (F.avg_pool2d(a, 2), F.avg_pool2d(b, 2), F.avg_pool2d(mm, 2))
    return tot / scales


def fill_invalid(lg, valid):
    """Invalid pixels of the log ground truth get the mean of the valid pixels (for the multi-scale gradient loss)."""
    mu = masked_mean(lg, valid)
    return torch.where(valid > 0.5, lg, mu.detach()*torch.ones_like(lg))


# ------------------------------------------------------------------ validation
@torch.no_grad()
def eval_depth(m, frozen_head, recs, device):
    """Validation scores after per-image median scaling. inflate = std of log depth in the valid pixels relative to the
    original head (the selection does not take an epoch above MAX_INFLATE)."""
    m.model.head.eval()
    S, A, D1, INF = [], [], [], []
    for r in recs:
        try:
            x = preprocess(r["rgb"])[None].to(device)[None]      # [1,1,3,H,W]
        except Exception as e:
            log("  [skip]", r["image_id"], e); continue
        H, W = x.shape[-2], x.shape[-1]
        feats = backbone_feats(m, x)
        pred = head_depth(m.model.head, feats, H, W).reshape(-1, 1, H, W)[0:1]
        base = head_depth(frozen_head, feats, H, W).reshape(-1, 1, H, W)[0:1]
        gt, valid = load_gt(r["depth"], H, W)
        gt, valid = gt.to(device), valid.to(device)
        if valid.sum() < 64:
            continue
        p = pred[valid > 0.5]; g = gt[valid > 0.5]
        sc = (g.median()/p.median().clamp_min(1e-9))          # per-image median scaling
        p = p*sc
        lg = torch.log(g.clamp_min(1e-6)); lp = torch.log(p.clamp_min(1e-6))
        dif = lp - lg
        S.append(float(torch.sqrt(((dif*dif).mean() - 0.85*dif.mean()**2).clamp_min(0))))
        A.append(float(((p-g).abs()/g).mean()))
        ratio = torch.maximum(p/g, g/p)
        D1.append(float((ratio < 1.25).float().mean()))
        s_ft = masked_std(torch.log(pred.clamp_min(1e-6)), valid)
        s_bs = masked_std(torch.log(base.clamp_min(1e-6)), valid)
        INF.append(float(s_ft/s_bs.clamp_min(1e-8)))
    f = lambda v: float(np.mean(v)) if v else float("nan")
    return {"silog": f(S), "absrel": f(A), "d1": f(D1), "inflate": f(INF) if INF else 1.0, "n": len(S)}


# ------------------------------------------------------------------ training
def run(vf, args, recs, DepthAnything3, device):
    val = [r for r in recs if r["fold"] == vf]
    train = [r for r in recs if r["fold"] != vf]
    vp = sorted({r["patient"] for r in val})
    log(f"\n===== fold {vf}: train={len(train)} val={len(val)}  val cases={vp}  seed={args.seed} =====")

    kw = {"revision": args.revision} if args.revision else {}
    m = DepthAnything3.from_pretrained(MODEL_ID, **kw).to(device)
    for p in m.parameters(): p.requires_grad_(False)
    log("  head frozen (only LoRA is trained)")
    m.model.backbone.eval()
    frozen_head = copy.deepcopy(m.model.head).eval()
    for p in frozen_head.parameters(): p.requires_grad_(False)
    tgt = inject_lora(m.model.backbone, r=LORA_RANK, alpha=LORA_ALPHA, dev=device)
    train_params = [p for p in m.model.backbone.parameters() if p.requires_grad]
    log(f"  LoRA r={LORA_RANK} in {len(tgt)} Linear layers "
        f"({sum(p.numel() for p in train_params)/1e6:.2f}M parameters)")
    opt = torch.optim.AdamW(train_params, lr=LR, weight_decay=WEIGHT_DECAY)

    base = eval_depth(m, frozen_head, val, device)
    log(f"[baseline] SILog={base['silog']:.4f} AbsRel={base['absrel']:.4f} d1={base['d1']:.4f}")

    best = base["silog"]                 # an epoch must beat the original model
    best_ep = 0; last_ep = 0; patience = 0
    lora_path = os.path.join(args.out, "lora.pt")
    hist = [{"epoch": 0, **base}]
    for ep in range(1, EPOCHS+1):
        last_ep = ep
        m.model.head.train()
        order = list(train); random.shuffle(order)
        tl = 0.0; nb = 0; skips = 0
        for r in order:
            try:
                x = preprocess(r["rgb"])[None].to(device)[None]     # [1,1,3,H,W]
            except Exception as e:
                log("  [skip]", r["image_id"], e); continue
            H, W = x.shape[-2], x.shape[-1]
            gt, valid = load_gt(r["depth"], H, W)
            gt, valid = gt.to(device), valid.to(device)
            feats, _ = m.model.backbone(x, cam_token=None, export_feat_layers=[],
                                        ref_view_strategy='saddle_balanced')
            pred = head_depth(m.model.head, feats, H, W).reshape(-1, 1, H, W)[0:1]
            loss = None
            if valid.sum() >= 64:
                lp = torch.log(pred.clamp_min(1e-6))
                lg = torch.log(gt.clamp_min(1e-6))
                li, _ = silog_loss(lp, lg, valid, lam=SILOG_LAM)
                if li is not None:
                    lg_ = gt_scale_loss(pred, gt, valid)
                    if lg_ is not None:
                        li = li + GT_SCALE_W*lg_
                    li = li + GRAD_W*grad_match_loss(lp, fill_invalid(lg, valid), valid)
                    loss = li
            if nb > 0 and nb % 50 == 0:
                log(f"    .. ep{ep:02d} {nb}/{len(order)} frames  loss={tl/max(nb,1):.4f}")
            if loss is None:
                skips += 1; continue
            if not torch.isfinite(loss):
                opt.zero_grad(); skips += 1; continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, CLIP)
            opt.step()
            tl += float(loss); nb += 1

        va = eval_depth(m, frozen_head, val, device)
        hist.append({"epoch": ep, "train_loss": tl/max(1, nb), "skips": skips, **va})
        ok_shape = va["inflate"] <= MAX_INFLATE
        score = va["silog"]
        if score != score:
            log("  WARNING: the validation SILog is NaN; this epoch cannot be chosen")
        improved = ok_shape and score == score and score < best - 1e-6
        log(f"  ep{ep:02d} loss={tl/max(1,nb):.4f} SILog={va['silog']:.4f} "
            f"AbsRel={va['absrel']:.4f} d1={va['d1']:.4f} inflate={va['inflate']:.3f}"
            + ("" if ok_shape else " [inflate>%.2f]" % MAX_INFLATE) + (f" skips={skips}" if skips else "")
            + ("  *best" if improved else ""))
        if improved:
            best, best_ep, patience = score, ep, 0
            torch.save({k: v for k, v in m.model.backbone.state_dict().items() if 'lora_' in k}, lora_path)
        else:
            patience += 1
            if patience >= PATIENCE:
                log(f"  early stop @ep{ep}, best@ep{best_ep}"); break
    if best_ep == 0:
        log("  WARNING: no epoch was better than the original model (best@ep0); no LoRA weights were saved")

    del m; torch.cuda.empty_cache()
    return {"fold": vf, "val_patients": vp, "baseline": base, "best_score": best, "best_ep": best_ep,
            "last_ep": last_ep, "select": "silog",
            "best_metrics": next((h for h in hist if h.get("epoch") == best_ep), None),
            "lora": lora_path if best_ep > 0 else None, "history": hist}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True,
                    help="folder with p<NN>/<NNNNNN>/rgb.png and depth.npy (the depth ground truth is not public)")
    ap.add_argument("--out", required=True, help="output folder (must be empty or absent)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default=SPLIT, help="split file (default: configs/depth_ft_split.json)")
    ap.add_argument("--exclude-ids", default=EXCLUDE_IDS,
                    help="frames to remove (default: configs/depth_ft_exclude_ids.json)")
    ap.add_argument("--revision", default=REVISION,
                    help="Hugging Face commit of the weights (default: the commit of the paper)")
    args = ap.parse_args()
    if os.path.isdir(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} is not empty")
    os.makedirs(args.out, exist_ok=True)
    global LOG_PATH; LOG_PATH = os.path.join(args.out, "train.log")
    random.seed(args.seed); torch.manual_seed(args.seed)

    spl = json.load(open(args.split, encoding="utf-8"))
    root = args.data_root.rstrip("/\\")
    recs = []
    for iid in spl["image_ids"]:
        case, idx = iid.split("_")
        d = "%s/%s/%s" % (root, case, idx)
        recs.append({"image_id": iid, "patient": case[1:], "fold": spl["fold_of_patient"][case[1:]],
                     "rgb": d + "/rgb.png", "depth": d + "/depth.npy"})
    _ex = set(json.load(open(args.exclude_ids, encoding="utf-8"))["ids"])
    n0 = len(recs)
    recs = [r for r in recs if r["image_id"] not in _ex]
    log(f"excluded by id: {n0} -> {len(recs)} ({n0-len(recs)} frames removed)  "
        f"list={args.exclude_ids} ({len(_ex)} ids)")
    ex = set(spl["exclude_patients"])
    n0 = len(recs)
    recs = [r for r in recs if r["patient"] not in ex]
    log(f"excluded cases {sorted(ex)}: {n0} -> {len(recs)} ({n0-len(recs)} frames removed)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from depth_anything_3.api import DepthAnything3
    log(f"dense-GT fine-tuning (relative depth / SILog)  n={len(recs)}  model={MODEL_ID}"
        f"  aspect kept, res={RES}")
    cfg = {"val_fold": spl["val_fold"], "epochs": EPOCHS, "patience": PATIENCE, "lr": LR, "clip": CLIP,
           "grad_w": GRAD_W, "select": "silog", "max_inflate": MAX_INFLATE, "model": MODEL_ID, "lora": LORA_RANK,
           "lora_alpha": LORA_ALPHA, "freeze_head": True, "exclude_patients": spl["exclude_patients"],
           "exclude_ids": args.exclude_ids, "silog_lam": SILOG_LAM, "gt_scale_w": GT_SCALE_W, "wd": WEIGHT_DECAY,
           "res": RES, "seed": args.seed, "split": args.split, "data_root": args.data_root, "device": device,
           "revision": args.revision}
    log("cfg: " + json.dumps(cfg))

    result = run(spl["val_fold"], args, recs, DepthAnything3, device)

    log("\n==================== SUMMARY (seed %d) ====================" % args.seed)
    log(f"{'fold':>5} {'base_SILog':>11} {'FT_SILog':>9} best@ep stop@ep  (selection=silog)")
    bm = result.get("best_metrics") or {}
    log(f"{result['fold']:>5} {result['baseline']['silog']:>11.4f} {bm.get('silog', float('nan')):>9.4f}"
        f"  {result['best_ep']:>6} {result['last_ep']:>7}")
    out = os.path.join(args.out, "result.json")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"model": MODEL_ID, "cfg": cfg, "results": [result]}, fh, indent=1)
    log("saved " + out)


if __name__ == "__main__":
    main()
