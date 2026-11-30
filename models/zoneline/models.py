"""DINOv3 ViT-S/16 encoder with a pyramid decoder, shared by the zone model and the line model."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DINOV3 = "facebook/dinov3-vits16-pretrain-lvd1689m"
PATCH = 16
EMBED_DIM = 384
TAP_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
UNFREEZE_LAST = 8
NUM_ZONE_CLASSES = 6
LINE_LABELS = ("silhouette", "ligament", "ridge")


class DinoEncoder(nn.Module):
    """Returns four token grids [B, D, H/16, W/16], shallow to deep. Only the last
    `unfreeze_last` transformer blocks and the final norm are trained."""

    def __init__(self, unfreeze_last: int = UNFREEZE_LAST) -> None:
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(DINOV3)
        depth = self.net.config.num_hidden_layers
        self.taps = [max(0, round(f * depth) - 1) for f in TAP_FRACTIONS]
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()
        for m in list(self.net.model.layer[-unfreeze_last:]) + [self.net.norm]:
            for p in m.parameters():
                p.requires_grad_(True)

    @property
    def trainable(self) -> bool:
        return any(p.requires_grad for p in self.net.parameters())

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.net.parameters() if p.requires_grad]

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.trainable:
            self.net.eval()
        return self

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        _, _, h, w = x.shape
        pad_h = (PATCH - h % PATCH) % PATCH
        pad_w = (PATCH - w % PATCH) % PATCH
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        gh, gw = (h + pad_h) // PATCH, (w + pad_w) // PATCH
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            out = self.net(pixel_values=x, output_hidden_states=True)
            grids = []
            for t in self.taps:
                hs = out.hidden_states[t + 1]
                n_extra = hs.shape[1] - gh * gw
                if n_extra > 0:
                    hs = hs[:, n_extra:, :]  # drop the class and register tokens
                grids.append(hs.transpose(1, 2).reshape(hs.shape[0], -1, gh, gw))
            return grids


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout), nn.GELU(),
    )


class PyramidDecoder(nn.Module):
    """Builds a feature pyramid from four same-stride ViT grids (the shallow grids are
    upsampled most), fuses it from deep to shallow and predicts at full resolution."""

    def __init__(self, embed_dim: int, out_ch: int, dim: int = 256, ups: tuple[int, ...] = (8, 4, 2, 1)) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(embed_dim, dim, 1, bias=False), nn.GroupNorm(8, dim), nn.GELU())
             for _ in range(4)])
        self.ups = ups
        self.fuse = nn.ModuleList([_block(dim * 2, dim) for _ in range(3)])
        self.head = nn.Sequential(_block(dim, 128), nn.Conv2d(128, out_ch, 1))

    def forward(self, grids: list[torch.Tensor], size) -> torch.Tensor:
        h, w = size
        lv = []
        for i, (g, u) in enumerate(zip(grids, self.ups)):
            f = self.lateral[i](g.float())
            if u > 1:
                f = F.interpolate(f, scale_factor=u, mode="bilinear", align_corners=False)
            lv.append(f)
        x = lv[3]
        for i, blk in enumerate(self.fuse):
            tgt = lv[2 - i]
            x = F.interpolate(x, size=tgt.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, tgt], dim=1))
        x = F.interpolate(x, size=(h // 4, w // 4), mode="bilinear", align_corners=False)
        x = self.head(x)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


class SegNet(nn.Module):
    """RGB [B, 3, H, W] -> logits [B, out_channels, H, W]."""

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.encoder = DinoEncoder()
        self.decoder = PyramidDecoder(EMBED_DIM, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x[:, :3]), x.shape[-2:])


def build_zone_model() -> SegNet:
    """Background + 5 surface zones."""
    return SegNet(NUM_ZONE_CLASSES)


def build_line_model() -> SegNet:
    """One sigmoid channel per line, in LINE_LABELS order."""
    return SegNet(len(LINE_LABELS))


def load_weights(model: nn.Module, path, device="cpu") -> dict:
    st = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model"])
    model.to(device).eval()
    return st
