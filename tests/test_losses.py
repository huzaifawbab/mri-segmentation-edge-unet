"""Unit tests for src/losses.py: SoftDiceLoss, DiceBCELoss, and the
per-sample metric functions, including the documented empty-mask and
recall-convention edge cases.
"""
import pytest
import torch

from src.training.losses import (
    DiceBCELoss,
    SoftDiceLoss,
    SegmentationMetricTracker,
    compute_per_sample_metrics,
)


# ---------------------------------------------------------------------------
# Shape / input validation
# ---------------------------------------------------------------------------

def test_rejects_non_4d_input():
    loss_fn = SoftDiceLoss()
    with pytest.raises(ValueError):
        loss_fn(torch.randn(2, 1, 8, 8).squeeze(0), torch.zeros(1, 8, 8))


def test_rejects_shape_mismatch():
    loss_fn = DiceBCELoss()
    logits = torch.randn(2, 1, 8, 8)
    targets = torch.zeros(2, 1, 16, 16)
    with pytest.raises(ValueError):
        loss_fn(logits, targets)


def test_compute_per_sample_metrics_rejects_multichannel():
    logits = torch.randn(2, 2, 8, 8)
    targets = torch.zeros(2, 2, 8, 8)
    with pytest.raises(ValueError):
        compute_per_sample_metrics(logits, targets)


# ---------------------------------------------------------------------------
# SoftDiceLoss / DiceBCELoss correctness
# ---------------------------------------------------------------------------

def test_soft_dice_loss_perfect_prediction_near_zero():
    # Large-magnitude logits matching the target exactly -> sigmoid saturates
    # near the target value -> Dice loss should approach 0.
    targets = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    logits = (targets * 2 - 1) * 20.0  # +20 where target=1, -20 where target=0
    loss_fn = SoftDiceLoss(smooth=1e-6)
    loss = loss_fn(logits, targets)
    assert loss.item() < 1e-3


def test_soft_dice_loss_worst_prediction_near_one():
    # Confidently WRONG predictions (inverted) -> Dice loss should approach 1.
    targets = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    logits = (targets * 2 - 1) * -20.0  # inverted confidence
    loss_fn = SoftDiceLoss(smooth=1e-6)
    loss = loss_fn(logits, targets)
    assert loss.item() > 0.99


def test_soft_dice_loss_rejects_non_positive_smooth():
    with pytest.raises(ValueError):
        SoftDiceLoss(smooth=0.0)
    with pytest.raises(ValueError):
        SoftDiceLoss(smooth=-1e-6)


def test_dice_bce_loss_rejects_both_weights_zero():
    with pytest.raises(ValueError):
        DiceBCELoss(bce_weight=0.0, dice_weight=0.0)


def test_dice_bce_loss_pure_bce_ablation_still_computes_dice_for_logging():
    # dice_weight=0.0 should still return a usable dice_loss component
    # (computed under no_grad for logging), not None/NaN.
    loss_fn = DiceBCELoss(bce_weight=1.0, dice_weight=0.0)
    logits = torch.randn(2, 1, 8, 8)
    targets = (torch.rand(2, 1, 8, 8) > 0.5).float()
    total, bce, dice = loss_fn.forward_components(logits, targets)
    assert torch.isfinite(total) and torch.isfinite(bce) and torch.isfinite(dice)
    assert torch.allclose(total, bce)  # dice_weight=0 -> total == bce term only


def test_dice_bce_loss_gradient_flows():
    loss_fn = DiceBCELoss()
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    targets = (torch.rand(2, 1, 8, 8) > 0.5).float()
    loss = loss_fn(logits, targets)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_dice_bce_loss_pos_weight_registered_as_buffer_and_moves_with_module():
    loss_fn = DiceBCELoss(pos_weight=2.0)
    assert "pos_weight" in dict(loss_fn.named_buffers())
    # .to() should not raise even though pos_weight is a buffer, not a param
    loss_fn.to("cpu")


def test_dice_bce_loss_rejects_non_positive_pos_weight():
    with pytest.raises(ValueError):
        DiceBCELoss(pos_weight=0.0)
    with pytest.raises(ValueError):
        DiceBCELoss(pos_weight=-1.0)


# ---------------------------------------------------------------------------
# compute_per_sample_metrics: empty-mask / false-positive-only edge cases
# ---------------------------------------------------------------------------

def test_both_empty_returns_empty_score_not_nan():
    # Model predicts nothing, ground truth has nothing -- the case this
    # guard exists for (an augmentation shifting a small tumor out of frame).
    logits = torch.full((1, 1, 8, 8), -20.0)  # sigmoid ~0 everywhere
    targets = torch.zeros(1, 1, 8, 8)
    metrics = compute_per_sample_metrics(logits, targets, empty_score=1.0)
    for key in ("dice", "iou", "precision", "recall"):
        assert torch.isfinite(metrics[key]).all()
        assert metrics[key].item() == pytest.approx(1.0)


def test_false_positive_only_sample_recall_is_zero_not_nan():
    # Ground truth empty, model predicts a false positive -- recall's
    # documented convention: 0.0, not the textbook-undefined 0/0.
    logits = torch.full((1, 1, 8, 8), 20.0)  # sigmoid ~1 everywhere -> all predicted positive
    targets = torch.zeros(1, 1, 8, 8)  # ground truth entirely empty
    metrics = compute_per_sample_metrics(logits, targets)
    assert metrics["recall"].item() == pytest.approx(0.0)
    assert metrics["precision"].item() == pytest.approx(0.0)


def test_false_negative_only_sample_precision_is_zero():
    # Ground truth has a tumor, model predicts nothing -- textbook precision
    # convention: 0 predictions made means 0 correct positive predictions.
    logits = torch.full((1, 1, 8, 8), -20.0)
    targets = torch.ones(1, 1, 8, 8)
    metrics = compute_per_sample_metrics(logits, targets)
    assert metrics["precision"].item() == pytest.approx(0.0)
    assert metrics["recall"].item() == pytest.approx(0.0)


def test_perfect_prediction_gives_dice_iou_one():
    targets = torch.zeros(1, 1, 8, 8)
    targets[:, :, 2:6, 2:6] = 1.0
    logits = (targets * 2 - 1) * 20.0
    metrics = compute_per_sample_metrics(logits, targets)
    assert metrics["dice"].item() == pytest.approx(1.0, abs=1e-4)
    assert metrics["iou"].item() == pytest.approx(1.0, abs=1e-4)


def test_per_sample_metrics_shape_matches_batch_size():
    logits = torch.randn(5, 1, 8, 8)
    targets = (torch.rand(5, 1, 8, 8) > 0.5).float()
    metrics = compute_per_sample_metrics(logits, targets)
    for key in ("dice", "iou", "precision", "recall"):
        assert metrics[key].shape == (5,)


# ---------------------------------------------------------------------------
# SegmentationMetricTracker: unbiased accumulation across unequal batches
# ---------------------------------------------------------------------------

def test_tracker_unbiased_mean_across_unequal_batches():
    # A naive mean-of-batch-means would weight a smaller final batch equally
    # to a larger one; this tracker must weight by actual sample count.
    tracker = SegmentationMetricTracker()

    big_logits = torch.full((8, 1, 4, 4), 20.0)
    big_targets = torch.ones(8, 1, 4, 4)  # perfect, dice=1.0 for all 8
    tracker.update(big_logits, big_targets)

    small_logits = torch.full((2, 1, 4, 4), -20.0)
    small_targets = torch.ones(2, 1, 4, 4)  # total miss, dice=0.0 for both
    tracker.update(small_logits, small_targets)

    result = tracker.compute()
    # Correct sample-weighted mean: (8*1.0 + 2*0.0) / 10 = 0.8
    # A buggy mean-of-batch-means would give (1.0 + 0.0) / 2 = 0.5
    assert result["dice"] == pytest.approx(0.8, abs=1e-3)
    assert result["n_samples"] == 10.0


def test_tracker_compute_before_update_raises():
    tracker = SegmentationMetricTracker()
    with pytest.raises(RuntimeError):
        tracker.compute()


def test_tracker_reset_clears_accumulated_state():
    tracker = SegmentationMetricTracker()
    tracker.update(torch.randn(2, 1, 4, 4), torch.zeros(2, 1, 4, 4))
    tracker.reset()
    with pytest.raises(RuntimeError):
        tracker.compute()
