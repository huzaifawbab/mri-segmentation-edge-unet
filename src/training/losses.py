"""Loss functions and unbiased segmentation metrics for BRISC 2025.
Built for HyperEdgeLMAUNet + BRISCDataset (4,793 tumor-bearing MRI slices):
• Input contract: Expects raw logits of shape (B, 1, H, W) and binary float
masks in {0.0, 1.0}.
• AMP stability: Forces float32 math inside losses and metrics to prevent
overflow/underflow under fp16/bf16 mixed precision.
• Fast GPU execution: Performs zero CPU-GPU synchronization inside training
forward() passes.
• Unbiased epoch metrics: Accumulates exact per-sample scores before dividing
by total samples, avoiding last-batch weighting bias on smaller final batches.
• Empty-mask NaN guard: Prevents 0/0 NaNs in case a random geometric augmentation
(e.g., Affine shift/crop) pushes a tiny pituitary tumor completely out of frame.
(Note: Raw BRISC segmentation images never have empty masks—the dataset paper
by Fateh et al., Scientific Data confirms all 1,207 non-tumorous scans from
the 6,000-image classification set are excluded, leaving 4,793 tumor slices.)
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn 
import torch.nn.functional as F 

def _validate_inputs(logits: torch.Tensor, targets: torch.Tensor) -> None:
    """ Rejects rank or shape mismatches before pytorch can silently broadcast"""
    if logits.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, C, H, W) logits, got shape {tuple(logits.shape)}"
        )
    if logits.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: logits {tuple(logits.shape)} vs "
            f"targets {tuple(targets.shape)}. Expected identical (B, C, H, W) tensors"
        )

class SoftDiceLoss(nn.Module):
    """Differentiable Soft Dice loss operating directly on raw logits.
    Args:
        smooth: Small constant (epsilon) added to top and bottom of the fraction.
            Prevents 0/0 division on empty masks and dampens massive gradient
            spikes when lesions are tiny.
        batch_dice: Controls where the division happens in the Dice formula:
            - True (Default / 3D Cube): Sums pixels across the entire batch
            (B, H, W) first, then divides once. Gives every pixel an equal
            vote—keeping gradients smooth and stable across empty or tiny
            slices, though large tumors can overshadow tiny ones if used alone.
            - False (Per-Image / 2D Slice): Sums over (H, W) and divides once
            per image, then averages. Gives every slice an equal vote—focusing
            more on per-image accuracy and small lesions, but causes noisy,
            unstable gradients on empty slices or tiny tumors.
    """

    def __init__(self, smooth: float = 1e-6, batch_dice: bool = True):
        super().__init__()
        if smooth <= 0.0:
            raise ValueError(f"smooth must be > 0, got {smooth}")
        self.smooth = smooth
        self.batch_dice = batch_dice

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        _validate_inputs(logits, targets)

        # Explicit fp32 prevents spatial-sum overflow/underflow under AMP autocast.
        probs = torch.sigmoid(logits.float())
        targets_fp32 = targets.float()

        reduce_dims = (0, 2, 3) if self.batch_dice else (2, 3)
        intersection = (probs * targets_fp32).sum(dim=reduce_dims)
        #cardinality: The total sum of predicted pixels plus total sum of target pixels.
        cardinality = probs.sum(dim=reduce_dims) + targets_fp32.sum(dim=reduce_dims)

        dice = (2 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()

class DiceBCELoss(nn.Module):
    """Weighted BCEWithLogitsLoss + SoftDiceLoss for binary MRI segmentation.

    Complementary roles on BRISC 2025 + HyperEdgeLMAUNet:
    - BCEWithLogitsLoss: Supplies steady gradients from epoch 1 (when overlap is
    near 0) and sharpens pixel probabilities across the decoder's 4x bilinear
    upsampling boundary.
    - Batch SoftDiceLoss: Counters strong foreground/background pixel imbalance
    and directly optimizes batch-level tumor overlap without slice-level spikes.

    Args:
        bce_weight: Weight on BCEWithLogitsLoss.
        dice_weight: Weight on SoftDiceLoss.
        smooth: Smoothing constant forwarded to SoftDiceLoss.
        batch_dice: Whether SoftDiceLoss aggregates across the mini-batch.
        pos_weight: Optional positive-class weight (float or tensor) for BCE.
            Registered as a module buffer so `.to(device)` moves it automatically.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        batch_dice: bool = True,
        pos_weight: Optional[Union[float, torch.Tensor]] = None,
    ):

        super().__init__()
        if bce_weight < 0.0 or dice_weight < 0.0 or (bce_weight + dice_weight) == 0:
            raise ValueError(
                f"bce_weight ({bce_weight}) and dice_weight ({dice_weight}) must be "
                "non-negative with at least one > 0."
            ) 
        
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.dice = SoftDiceLoss(smooth=smooth, batch_dice=batch_dice)

        pw_tensor: Optional[torch.Tensor] = None
        if pos_weight is not None:
            pw_tensor = torch.as_tensor(pos_weight, dtype=torch.float32).detach().clone()
            if (pw_tensor <= 0).any():
                raise ValueError("pos_weight must be > 0")
            if pw_tensor.ndim == 0:
                pw_tensor = pw_tensor.view(1, 1, 1, 1)
            elif pw_tensor.ndim == 1:
                pw_tensor = pw_tensor.view(1, -1, 1, 1)
            
        self.register_buffer("pos_weight", pw_tensor)
    
    def forward_components(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        """Returns (total_loss, bce_loss, dice_loss) in a single pass for training and logging.
        If a loss weight is 0.0 (e.g., pure-BCE or pure-Dice ablation runs), the
        unused loss is still calculated inside torch.no_grad() so you can log
        it without wasting VRAM or autograd tracking on dead operations.
        """
        _validate_inputs(logits, targets)

        logits_fp32 = logits.float()
        targets_fp32 = targets.float()

        if self.bce_weight > 0.0:
            bce_loss = F.binary_cross_entropy_with_logits(
                logits_fp32, targets_fp32, pos_weight=self.pos_weight
            )
        else:
            with torch.no_grad():
                bce_loss = F.binary_cross_entropy_with_logits(
                    logits_fp32, targets_fp32, pos_weight=self.pos_weight
                )
        
        if self.dice_weight > 0.0:
            dice_loss = self.dice(logits_fp32, targets_fp32)
        else:
            with torch.no_grad():
                dice_loss = self.dice(logits_fp32, targets_fp32)

        total_loss = (
            (self.bce_weight * bce_loss if self.bce_weight > 0.0 else 0.0)
            + (self.dice_weight * dice_loss if self.dice_weight > 0.0 else 0.0)
        )

        return total_loss, bce_loss, dice_loss
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total_loss, _, _ = self.forward_components(logits, targets)
        return total_loss


@torch.no_grad()
def compute_per_sample_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    empty_score: float = 1.0,
) -> Dict[str, torch.Tensor]:

    """Computes exact, eps-free per-sample binary segmentation metrics on a batch.

    Returns 1D tensors of shape (B,) so callers can compute unbiased dataset-level
    mean/std across unequal final batches (`drop_last=False`). Guards against
    0/0 NaNs if the model predicts an all-zero mask (common early in training) or
    if a geometric augmentation shifts a small tumor (e.g., pituitary) entirely
    out of the 256x256 crop window on a given sample—not because BRISC's
    segmentation split contains `no_tumor` scans (it excludes them; only BRISC's
    classification split includes `no_tumor`).

    Empty-mask / zero-denominator convention:
    - Both target and prediction empty (`TP = FP = FN = 0`): all metrics return
      `empty_score` (default `1.0`).
    - All-zero prediction on a tumor slice (`TP = FP = 0, FN > 0`): `precision`
      is mathematically 0/0 (undefined) and is assigned `0.0` by convention.
    - Positive prediction on an empty target (`TP = FN = 0, FP > 0`): `recall`
      is mathematically 0/0 (undefined) and is assigned `0.0` by convention.

    Args:
        logits: Raw binary logits of shape (B, 1, H, W).
        targets: Binary ground-truth masks of shape (B, 1, H, W) in {0, 1}.
        threshold: Sigmoid probability threshold.
        empty_score: Fallback score when both target and prediction are empty.

    Returns:
        Dict of 1D tensors of length B: `"dice"`, `"iou"`, `"precision"`, `"recall"`.
    """

    _validate_inputs(logits, targets)
    if logits.shape[1] != 1:
        raise ValueError(
            f"compute_per_sample_metrics expects binary (B, 1, H, W) tensors, "
            f"got C={logits.shape[1]}."
        )
    probs = torch.sigmoid(logits.float())
    preds = (probs > threshold).reshape( logits.shape[0], -1)
    targs = (targets.float() > 0.5).reshape(targets.shape[0], -1)

    tp = (preds & targs).sum(dim=1).float() 
    fp = (preds & ~targs).sum(dim=1).float()
    fn = (~preds & targs).sum(dim=1).float()

    has_tumor = (tp + fn) > 0
    has_pred = (tp + fp) > 0
    both_empty = ~has_tumor & ~has_pred
    
    empty_fill = torch.full_like(tp, float(empty_score))
    zero_fill = torch.zeros_like(tp)

    # clamp_min(1.0) guards masked-out 0/0 branches without adding eps bias to real scores.
    dice = torch.where(
        both_empty, empty_fill, (2.0 * tp) / (2.0 * tp + fp + fn).clamp_min(1.0)
    )
    
    iou = torch.where(
        both_empty, empty_fill, tp / (tp + fp + fn).clamp_min(1.0)
    )

    precision = torch.where(
        has_pred,
        tp / (tp + fp).clamp_min(1.0),
        torch.where(both_empty, empty_fill, zero_fill),
    )

    recall = torch.where(
        has_tumor,
        tp / (tp + fn).clamp_min(1.0),
        torch.where(both_empty, empty_fill, zero_fill),
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
    }

class SegmentationMetricTracker:
    """Epoch-level metric accumulator shared by `train.py` and `evaluate.py`."""

    _KEYS = ("dice", "iou", "precision", "recall")

    def __init__(self, threshold: float = 0.5, empty_score: float = 1.0):
        self.threshold = threshold
        self.empty_score = empty_score
        self.reset()

    def reset(self) -> None:
        self._storage: Dict[str, List[torch.Tensor]] = {k: [] for k in self._KEYS}

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        batch_metrics = compute_per_sample_metrics(
            logits, targets, threshold=self.threshold, empty_score=self.empty_score
        )
        for key in self._KEYS:
            self._storage[key].append(batch_metrics[key].detach().cpu())

    @staticmethod
    def _mean_std(values: torch.Tensor) -> Tuple[float, float]:
        mean = values.mean().item()
        std = values.std(unbiased=True).item() if values.numel() > 1 else 0.0
        return mean, std
    
    def compute(self) -> Dict[str, float]:
        if not self._storage["dice"]:
            raise RuntimeError("No batches accumulated. Call update() before compute().")
        
        summary: Dict[str, float] = {}
        n_samples = 0
        for key in self._KEYS:
            values = torch.cat(self._storage[key])
            n_samples = values.numel()
            mean, std = self._mean_std(values)
            summary[key] = mean
            summary[f"{key}_std"] = std
        
        summary["n_samples"] = float(n_samples)
        return summary









