"""Learning curves and Grad-CAM++ qualitative analysis for BRISC 2025."""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.dataset import get_transforms
from src.models.repvit_unet import HyperEdgeLMAUNet

logger = logging.getLogger(__name__)

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_TUMOR_ORDER = ("glioma", "meningioma", "pituitary")


def _save_fig(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight", facecolor="white")
    tmp.replace(path)
    plt.close(fig)


def plot_learning_curves(
    history_path: Path,
    output_dir: Path,
    compare_history_path: Optional[Path] = None,
) -> Path:
    """Plots a 1x3 diagnostic figure: Total Loss, Loss Components, and Val Dice/IoU."""
    history = json.loads(history_path.read_text(encoding="utf-8"))
    comp = (
        json.loads(compare_history_path.read_text(encoding="utf-8"))
        if compare_history_path
        else None
    )

    ep = [r["epoch"] for r in history]
    val_dice = np.array([r["val"]["dice"] for r in history], dtype=np.float64)
    val_std = np.array([r["val"].get("dice_std", 0.0) for r in history], dtype=np.float64)
    best_i = int(np.argmax(val_dice))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.2))

    ax1.plot(ep, [r["train"]["loss"] for r in history], lw=2, label="Train")
    ax1.plot(ep, [r["val"]["loss"] for r in history], lw=2, label="Val")
    if comp:
        ax1.plot([r["epoch"] for r in comp], [r["val"]["loss"] for r in comp], "--", lw=1.8, label="Ablation Val")
    ax1.axvline(ep[best_i], color="gray", ls=":", lw=1)
    ax1.set(title="DiceBCE Loss", xlabel="Epoch", ylabel="Loss")

    ax2.plot(ep, [r["train"]["bce_loss"] for r in history], lw=1.5, label="Train BCE")
    ax2.plot(ep, [r["val"]["bce_loss"] for r in history], "--", lw=1.8, label="Val BCE")
    ax2.plot(ep, [r["train"]["dice_loss"] for r in history], lw=1.5, label="Train Dice")
    ax2.plot(ep, [r["val"]["dice_loss"] for r in history], "--", lw=1.8, label="Val Dice")
    ax2.set(title="Loss Components", xlabel="Epoch", ylabel="Loss")

    ax3.plot(ep, val_dice, lw=2.2, color="#2ca02c", label=f"Val Dice (best={val_dice[best_i]:.4f})")
    ax3.fill_between(ep, np.clip(val_dice - val_std, 0, 1), np.clip(val_dice + val_std, 0, 1), color="#2ca02c", alpha=0.12)
    ax3.plot(ep, [r["val"]["iou"] for r in history], lw=1.8, color="#9467bd", label="Val IoU")
    if comp:
        c_dice = [r["val"]["dice"] for r in comp]
        ax3.plot([r["epoch"] for r in comp], c_dice, "--", lw=1.8, color="#ff7f0e", label=f"Ablation Dice ({max(c_dice):.4f})")
    ax3.scatter([ep[best_i]], [val_dice[best_i]], color="#d62728", s=40, zorder=5)
    ax3.set(title="Validation Metrics", xlabel="Epoch", ylabel="Score", ylim=(0.0, 1.02))

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    out_path = output_dir / "learning_curves.png"
    _save_fig(fig, out_path)
    logger.info("Saved %s", out_path)
    return out_path


def _resolve_target_layer(model: nn.Module, name: Optional[str]) -> Tuple[str, nn.Module]:
    """Resolves explicit dotted path or auto-picks a safe decoder activation.

    Prefers `post_residual_relu` modules specifically, NOT any ReLU6/ReLU/GELU
    found in the decoder. This matters because DSConv2d (src/models/decoder.py)
    reuses a single `self.relu` instance twice per forward when
    final_activation=True (once after its depthwise stage, once after its
    pointwise stage) -- confirmed directly: hooking that shared module pairs
    the activation from its second call with the gradient from its first
    (hooks fire in forward order; gradients arrive in reverse), producing a
    channel-count mismatch (64 vs 32) that crashes Grad-CAM++ immediately.
    `post_residual_relu` is a separate, dedicated module per DecoderBlockDS,
    called exactly once per forward, so it carries no such risk.
    """
    if name:
        return name, model.get_submodule(name)

    safe = [(n, m) for n, m in model.named_modules() if n.endswith("post_residual_relu")]
    if safe:
        return safe[-1]

    logger.warning(
        "No post_residual_relu module found; falling back to a broader "
        "activation search. If the picked layer is reused more than once "
        "per forward pass (e.g. a DSConv2d with final_activation=True), "
        "Grad-CAM++ will raise a shape-mismatch error -- pass --target-layer "
        "explicitly to a single-use module instead."
    )
    acts = [
        (n, m) for n, m in model.named_modules()
        if n and not n.startswith("encoder.") and isinstance(m, (nn.ReLU6, nn.ReLU, nn.GELU))
    ]
    if acts:
        return acts[-1]
    convs = [
        (n, m) for n, m in model.named_modules()
        if n and isinstance(m, nn.Conv2d) and m.out_channels > 1
    ]
    if not convs:
        raise RuntimeError("No suitable Grad-CAM++ target layer found.")
    return convs[-1]


class SegmentationGradCAMPlusPlus:
    """Grad-CAM++ via forward + tensor grad hooks (safe around in-place ReLU6)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._acts: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None
        self._handle = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _m: nn.Module, _in: Any, out: torch.Tensor) -> None:
        self._acts = out.detach().float().clone()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g.detach().float().clone()))

    def __enter__(self) -> "SegmentationGradCAMPlusPlus":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._handle.remove()

    def generate(
        self, img: torch.Tensor, gt_mask: torch.Tensor, threshold: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._acts = self._grads = None

        with torch.enable_grad():
            logits = self.model(img.detach().clone().requires_grad_(True))
            probs = torch.sigmoid(logits.detach().float())
            pred_mask = (probs > threshold).float()
            region = pred_mask if pred_mask.sum() > 0 else gt_mask.to(logits.device, logits.dtype)
            score = (logits * region).sum() if region.sum() > 0 else logits.sum()
            score.backward()

        acts, grads = self._acts, self._grads
        if acts is None or grads is None:
            raise RuntimeError("Grad-CAM++ hooks captured no activations/gradients.")

        g2, g3 = grads.pow(2), grads.pow(3)
        denom = 2.0 * g2 + acts.sum(dim=(2, 3), keepdim=True) * g3
        safe_denom = torch.where(denom.abs() > 1e-7, denom, torch.ones_like(denom))
        alpha = torch.where((grads > 0) & (denom.abs() > 1e-7), g2 / safe_denom, torch.zeros_like(grads))
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        span = cam_np.max() - cam_np.min()
        cam_np = (cam_np - cam_np.min()) / span if span > 1e-8 else np.zeros_like(cam_np)
        return probs.squeeze().cpu().numpy(), cam_np


def _select_samples(csv_path: Path) -> List[Dict[str, Any]]:
    """Selects Best, Median, and Worst slice per BRISC tumor type."""
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = [
            {**r, "dice": float(r["dice"]), "iou": float(r["iou"])}
            for r in csv.DictReader(f)
        ]

    types = [t for t in _TUMOR_ORDER if any(r.get("tumor_type") == t for r in rows)] or ["all"]
    selected: List[Dict[str, Any]] = []
    for t in types:
        sub = sorted([r for r in rows if t == "all" or r.get("tumor_type") == t], key=lambda r: r["dice"])
        seen = set()
        for tag, rec in (("Best", sub[-1]), ("Median", sub[len(sub) // 2]), ("Worst", sub[0])):
            if rec["filename"] not in seen:
                seen.add(rec["filename"])
                selected.append({**rec, "tag": tag})
    return selected


def _overlay_masks(rgb: np.ndarray, gt: np.ndarray, pred: Optional[np.ndarray] = None) -> np.ndarray:
    out, gt_b = rgb.copy(), gt > 0.5
    if pred is None:
        out[gt_b] = 0.55 * out[gt_b] + 0.45 * np.array([0.0, 0.85, 1.0], dtype=np.float32)
        return np.clip(out, 0, 1)
    pr_b = pred > 0.5
    for mask, color in (
        (gt_b & pr_b, [0.15, 0.85, 0.25]),
        (~gt_b & pr_b, [0.95, 0.20, 0.20]),
        (gt_b & ~pr_b, [1.00, 0.82, 0.10]),
    ):
        out[mask] = 0.55 * out[mask] + 0.45 * np.array(color, dtype=np.float32)
    return np.clip(out, 0, 1)


def generate_qualitative_grid(
    checkpoint_path: Path,
    data_dir: Path,
    metrics_csv: Path,
    output_dir: Path,
    split: str = "test",
    target_layer: Optional[str] = None,
    threshold: float = 0.5,
) -> Path:
    """Renders 4-panel grid: Input MRI | Ground Truth | TP/FP/FN | Grad-CAM++."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})

    model = HyperEdgeLMAUNet(
        in_channels=3,
        n_classes=1,
        backbone=cfg.get("backbone", "repvit_m0_9.dist_450e_in1k"),
        pretrained=False,
        decoder_attention=tuple(bool(x) for x in cfg.get("decoder_attention", (True, True, False))),
    ).to(device)
    if ckpt.get("is_reparameterized", False):
        model.reparameterize()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    layer_name, layer_mod = _resolve_target_layer(model, target_layer)
    logger.info("Grad-CAM++ target layer: %s", layer_name)

    selected = _select_samples(metrics_csv)
    split_dir = data_dir / ("test" if split == "test" else "train")
    masks_by_stem = {
        p.stem: p for p in (split_dir / "masks").iterdir() if p.suffix.lower() in _IMG_EXTS
    }
    tf = get_transforms("val")
    cmap = plt.get_cmap("inferno")

    fig, axes = plt.subplots(len(selected), 4, figsize=(12, 2.7 * len(selected) + 0.8), squeeze=False)
    titles = ("Input MRI", "Ground Truth", "Prediction (TP / FP / FN)", "Grad-CAM++")

    with SegmentationGradCAMPlusPlus(model, layer_mod) as cam_engine:
        for row_i, rec in enumerate(selected):
            fname = rec["filename"]
            img_bgr = cv2.imread(str(split_dir / "images" / fname))
            mask_gray = cv2.imread(str(masks_by_stem[Path(fname).stem]), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or mask_gray is None:
                raise FileNotFoundError(f"Failed to read image/mask for {fname}")

            aug = tf(image=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), mask=(mask_gray > 127).astype(np.float32))
            img_t = aug["image"]
            gt_t = (aug["mask"] if torch.is_tensor(aug["mask"]) else torch.tensor(aug["mask"])).float()
            gt_t = (gt_t.unsqueeze(0) if gt_t.ndim == 2 else gt_t) > 0.5

            prob_np, cam_np = cam_engine.generate(img_t.unsqueeze(0).to(device), gt_t.unsqueeze(0).float(), threshold)
            rgb = np.clip(img_t.permute(1, 2, 0).numpy() * _STD + _MEAN, 0, 1)
            gt_np = gt_t.squeeze(0).numpy().astype(np.float32)

            panels = (
                rgb,
                _overlay_masks(rgb, gt_np),
                _overlay_masks(rgb, gt_np, (prob_np > threshold).astype(np.float32)),
                np.clip(0.55 * rgb + 0.45 * cmap(cam_np)[..., :3], 0, 1),
            )
            for col_i, (ax, panel) in enumerate(zip(axes[row_i], panels)):
                ax.imshow(panel)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_i == 0:
                    ax.set_title(titles[col_i], fontsize=10.5, fontweight="bold")
            axes[row_i, 0].set_ylabel(
                f"{rec.get('tumor_type', '').capitalize()} ({rec['tag']})\nDice {rec['dice']:.3f} | IoU {rec['iou']:.3f}",
                fontsize=9, fontweight="bold",
            )

    fig.legend(
        handles=[
            Patch(facecolor="#26d940", label="TP"),
            Patch(facecolor="#f23333", label="FP"),
            Patch(facecolor="#ffd11a", label="FN"),
        ],
        loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005),
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    out_path = output_dir / "qualitative_gradcam_grid.png"
    _save_fig(fig, out_path)
    logger.info("Saved %s", out_path)
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Plot BRISC training curves and Grad-CAM++ grids.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--history", type=Path, default=None)
    p.add_argument("--compare-history", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--metrics-csv", type=Path, default=None)
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--target-layer", type=str, default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    if args.history is None and args.checkpoint is None:
        p.error("Provide --history and/or --checkpoint.")
    if args.checkpoint and not (args.data_dir and args.metrics_csv):
        p.error("--checkpoint requires --data-dir and --metrics-csv.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.history:
        plot_learning_curves(args.history, args.output_dir, args.compare_history)
    if args.checkpoint:
        generate_qualitative_grid(
            args.checkpoint, args.data_dir, args.metrics_csv, args.output_dir,
            args.split, args.target_layer, args.threshold,
        )


if __name__ == "__main__":
    main()
