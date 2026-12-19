"""3-channel [NC, Nucleus, RBC] U-Net segmentation with BCE + Dice loss and HSV baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models, transforms


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy + Soft Dice loss (Section 2.2 of Kaji et al., 2025)."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets, dim=dims)
        cardinality = torch.sum(probs + targets, dim=dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (cardinality + self.smooth)).mean()
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss


class _ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleUNet(nn.Module):
    """U-Net with EfficientNet-B0 encoder producing 3 binary mask channels (R=NC, G=Nucleus, B=RBC)."""

    def __init__(self, pretrained: bool = True, out_channels: int = 3) -> None:
        super().__init__()
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        feats = tv_models.efficientnet_b0(weights=weights).features
        # Spatial reductions of torchvision EfficientNet-B0 features:
        # [0..1] -> 1/2 (16 ch), [2] -> 1/4 (24 ch), [3] -> 1/8 (40 ch), [4..5] -> 1/16 (112 ch), [6..8] -> 1/32 (1280 ch)
        self.enc1 = nn.Sequential(feats[0], feats[1])
        self.enc2 = feats[2]
        self.enc3 = feats[3]
        self.enc4 = nn.Sequential(feats[4], feats[5])
        self.enc5 = nn.Sequential(feats[6], feats[7], feats[8])

        self.dec4 = _ConvBNReLU(1280 + 112, 256)
        self.dec3 = _ConvBNReLU(256 + 40, 128)
        self.dec2 = _ConvBNReLU(128 + 24, 64)
        self.dec1 = _ConvBNReLU(64 + 16, 32)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[-2:]
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        s5 = self.enc5(s4)

        d4 = self.dec4(torch.cat([F.interpolate(s5, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        out = F.interpolate(d1, size=in_size, mode="bilinear", align_corners=False)
        return self.head(out)


def build_unet(pretrained: bool = True, out_channels: int = 3) -> nn.Module:
    """Use `segmentation_models_pytorch` U-Net(efficientnet-b0) when installed, else built-in `SimpleUNet`."""
    try:
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name="efficientnet-b0",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=out_channels,
        )
    except ImportError:
        return SimpleUNet(pretrained=pretrained, out_channels=out_channels)


def hsv_threshold_mask(img: Image.Image) -> Image.Image:
    """Zero-training heuristic HSV mask fallback (`R`: nucleated cell, `G`: nucleus, `B`: RBC)."""
    hsv = np.asarray(img.convert("HSV"))
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    nc_mask = sat > 65
    nucleus_mask = (sat > 110) & (val < 175)
    rbc_mask = (sat >= 20) & (sat <= 65) & (val < 225) & (~nc_mask)

    out = np.zeros((hsv.shape[0], hsv.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = 255 * nc_mask.astype(np.uint8)
    out[:, :, 1] = 255 * nucleus_mask.astype(np.uint8)
    out[:, :, 2] = 255 * rbc_mask.astype(np.uint8)
    return Image.fromarray(out)


class _PairedSegmentationDataset(Dataset):
    def __init__(self, img_dir: Path, mask_dir: Path, crop_size: int = 256) -> None:
        self.pairs: list[tuple[Path, Path]] = []
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            cand = mask_dir / f"{img_path.stem}.png"
            if cand.is_file():
                self.pairs.append((img_path, cand))
        if not self.pairs:
            raise ValueError(f"No matching <stem>.jpg/png + <stem>.png pairs in {img_dir} and {mask_dir}.")
        self.crop_size = int(crop_size)
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_p, msk_p = self.pairs[idx]
        with Image.open(img_p) as im_f, Image.open(msk_p) as mk_f:
            im = im_f.convert("RGB").resize((self.crop_size, self.crop_size), Image.Resampling.BILINEAR)
            mk = mk_f.convert("RGB").resize((self.crop_size, self.crop_size), Image.Resampling.NEAREST)
        x = self.norm(self.to_tensor(im))
        y = (self.to_tensor(mk) > 0.5).float()
        return x, y


def train_unet_segmentation(
    image_dir: str | Path,
    mask_dir: str | Path,
    output_checkpoint: str | Path,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 1e-3,
    crop_size: int = 256,
    pretrained: bool = True,
    device: str = "auto",
) -> Path:
    """Train U-Net segmentation model with BCE + Dice loss, AdamW, and cosine annealing."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ds = _PairedSegmentationDataset(Path(image_dir), Path(mask_dir), crop_size=crop_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = build_unet(pretrained=pretrained, out_channels=3).to(dev)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

    out_path = Path(output_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "crop_size": crop_size}, out_path)
    return out_path


@torch.no_grad()
def predict_masks_directory(
    image_dir: str | Path,
    output_dir: str | Path,
    checkpoint: str | Path | None = None,
    device: str = "auto",
) -> list[Path]:
    """Generate 3-channel `[NC, Nucleus, RBC]` mask PNGs for a directory of RGB field images."""
    src_dir = Path(image_dir)
    dst_dir = Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    written: list[Path] = []

    if checkpoint is None:
        for p in img_files:
            with Image.open(p) as im:
                mask = hsv_threshold_mask(im.convert("RGB"))
            out_p = dst_dir / f"{p.stem}.png"
            mask.save(out_p)
            written.append(out_p)
        return written

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ckpt = torch.load(Path(checkpoint), map_location=dev, weights_only=False)
    model = build_unet(pretrained=False, out_channels=3).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    to_tensor = transforms.ToTensor()
    norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    for p in img_files:
        with Image.open(p) as im_f:
            rgb = im_f.convert("RGB")
            orig_w, orig_h = rgb.size
            pad_w = ((orig_w + 31) // 32) * 32
            pad_h = ((orig_h + 31) // 32) * 32
            resized = rgb.resize((pad_w, pad_h), Image.Resampling.BILINEAR)

        x = norm(to_tensor(resized)).unsqueeze(0).to(dev)
        probs = torch.sigmoid(model(x)).squeeze(0).cpu().numpy()  # (3, H, W)
        mask_arr = (probs.transpose(1, 2, 0) > 0.5).astype(np.uint8) * 255
        mask_pil = Image.fromarray(mask_arr).resize((orig_w, orig_h), Image.Resampling.NEAREST)
        out_p = dst_dir / f"{p.stem}.png"
        mask_pil.save(out_p)
        written.append(out_p)
    return written
