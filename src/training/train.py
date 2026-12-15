"""Training pipeline for HyperEdgeLMAUNet on BRISC 2025 MRI tumor segmentation.
Design guarantees:
• Zero test-set leakage: Discards test_loader at startup; reserves test data
exclusively for src/evaluate.py.
• Smart optimizer grouping: Uses differential learning rates for the ImageNet-pretrained
RepViT-M0.9 encoder vs. randomly initialized decoder/head, while excluding
normalization layers and biases from weight decay.
• Safe AMP (fp16/bf16): Unscales GradScaler gradients before gradient
clipping and fails fast if a loss becomes NaN/inf.
• Low CPU-GPU sync overhead: Accumulates metrics as GPU tensors across the epoch
and syncs to CPU once at epoch end (validation has 0 per-batch syncs; training
requires 1 per-batch sync for the host-side isfinite(loss) fail-fast check).
• Crash-safe Colab/Kaggle resume: Atomically writes last_model.pt, best_model.pt,
and history.json after each epoch (resumes cleanly from the last epoch,
though not bit-exact since RNG state is not saved).
• Unfused checkpoints (is_reparameterized=False): Always saves multi-branch
training weights; defers model.reparameterize() to evaluation and edge export.
"""

import argparse
import contextlib
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path 
from typing import Any, Optional, Tuple

import numpy as np 
import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader

from src.data.dataloader import get_dataloaders
from src.training.losses import DiceBCELoss, SegmentationMetricTracker
from src.models.repvit_unet import HyperEdgeLMAUNet

logger = logging.getLogger(__name__)

@dataclass
class TrainConfig:
    """Serializable configuration for a single training or ablation run."""

    data_dir: str 
    output_dir: str = "runs/repvit/unet"

    #Architecture
    backbone: str = "repvit_m0_9.dist_450e_in1k"  
    pretrained: bool = True
    decoder_attention: tuple[bool, bool, bool] = (True, True, False)

    #Data
    batch_size: int = 16
    val_split: float = 0.15
    num_workers: int = 2

    #Optimization
    epochs: int = 50
    lr: float = 3e-4
    encoder_lr_scale: float = 0.3
    min_lr_ratio: float = 0.01
    weight_decay: float = 1e-2
    warmup_epochs: int = 5
    grad_clip_norm: float = 1.0

    #Loss
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    pos_weight: Optional[float] = None

    #Early stopping and precision
    patience: int = 10
    min_delta: float = 1e-4
    amp_dtype: str = "fp16"   # "fp16" | "bf16" | "none"
    seed: int = 42
    resume: Optional[str] = None

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be greater than 1, got {self.epochs}")
        if self.batch_size < 2:
            raise ValueError(
                f"batch_size must be >= 2 for btach norm stability, got {self.batch_size}"
            )
        if self.lr <= 0.0 or self.encoder_lr_scale <= 0.0:
            raise ValueError(
                "lr and encoder_lr_scale must be >0."
            )
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be [0, 1], got {self.min_lr_ratio}")
        if self.warmup_epochs < 0:
            raise ValueError(f"Warmup_epochs must be >= 0, got {self.warmup_epochs}")
        if self.grad_clip_norm < 0.0:
            raise ValueError(f"grad_clip_norm must be >= 0, got {self.grad_clip_norm}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if len(self.decoder_attention) != 3:
            raise ValueError(
                f"decoder_attention must have 3 booleans, got {self.decoder_attention}"
            )
        if self.amp_dtype not in {"fp16", "bf16", "none"}:
            raise ValueError(
                 f"amp_dtype must be 'fp16', 'bf16', or 'none', got {self.amp_dtype!r}"
            )

def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for reproducible training.

    Note: Intentionally does NOT call `torch.use_deterministic_algorithms(True)`
    strictly, because CUDA's backward pass for `F.interpolate(..., mode='bilinear')`
    (used for the 4x upsample in HyperEdgeLMAUNet) lacks a deterministic kernel
    and would raise a RuntimeError. Setting `cudnn.deterministic = True` and
    `cudnn.benchmark = False` reduces, but does not eliminate, GPU nondeterminism.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False 

def _resolve_amp(device: torch.device, amp_dtype: str) -> Tuple[bool, torch.dtype]:
    """Resolves autocast enablement and dtype safety for the active device"""
    if amp_dtype == "none" or device.type != "cuda":
        if amp_dtype != "none" and device.type != "cuda":
            logger.info("AMP disabled because active device  is %s.", device.type)
        return False, torch.float32

    if amp_dtype == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        logger.warning("bf16 not supported on this gpu. falling back tp fp16")
        return True, torch.float16

    return True, torch.float16

def build_optimizer(model: HyperEdgeLMAUNet, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Builds AdamW with differential encoder LR and no weight decay on norms/biases."""
    enc_decay: list[nn.parameter] = []
    enc_no_decay: list[nn.parameter] = []
    dec_decay: list[nn.Parameter] = []
    dec_no_decay: list[nn.parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or name.endswith(".bias")
        is_encoder = name.startswith("encoder.")

        if is_encoder:
            (enc_no_decay if is_no_decay else enc_decay).append(param)
        else:
            (dec_no_decay if is_no_decay else dec_decay).append(param)
    
    if not (enc_no_decay or enc_decay) or not (dec_no_decay or dec_decay):
        raise RuntimeError(
            "Expected non-empty trainable parameter groups for both `encoder.*` "
            "and decoder/head modules. Check model attribute names."
        )
    
    encoder_lr = cfg.lr * cfg.encoder_lr_scale
    param_groups = [
        {"params": enc_decay ,"lr": encoder_lr ,"weight_decay": cfg.weight_decay ,"name": "encoder_decay" },
        {"params": enc_no_decay ,"lr": encoder_lr ,"weight_decay": 0.0 ,"name": "encoder_no_decay" },
        {"params": dec_decay ,"lr": cfg.lr ,"weight_decay": cfg.weight_decay ,"name": "decoder_decay" },
        {"params": dec_no_decay ,"lr": cfg.lr ,"weight_decay": 0.0 ,"name": "decoder_no_decay" },
    ]
    # Drop any empty sub-group while preserving group metadata.
    param_groups = [g for g in param_groups if g["params"]]
    return torch.optim.AdamW(param_groups)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    """Builds a linear-warmup + cosine-annealing LR scheduler via `LambdaLR`.

    Schedule behavior:
        1. Warmup (`epoch < warmup_epochs`): Linearly ramps LR multiplier from
           `1 / warmup_epochs` up to `1.0`.
        2. Cosine Decay (`epoch >= warmup_epochs`): Anneals LR multiplier along
           a half-cosine curve over `T_decay = epochs - warmup_epochs` down to
           `min_lr_ratio`.

    Why `LambdaLR` instead of `SequentialLR(LinearLR, CosineAnnealingLR)`:
        - Avoids PyTorch's deprecation warning triggered when `SequentialLR`
          crosses milestone boundaries.
        - Avoids `ZeroDivisionError` in `CosineAnnealingLR(T_max=epochs - warmup_epochs)`
          during short smoke-test runs where `epochs <= warmup_epochs`.
    """
    effective_warmup = min(cfg.warmup_epochs, max(0, cfg.epochs - 1))
    total_epochs = cfg.epochs
    min_ratio = cfg.min_lr_ratio

    def lr_lambda(epoch: int) -> float:
        if effective_warmup > 0:
            if epoch < effective_warmup:
                return float(epoch + 1) / float(effective_warmup)
            progress = min(
                1.0, 
                float(epoch + 1 - effective_warmup) 
                / float(max(1, total_epochs - effective_warmup)),
            ) 
        else:
            progress = min(1.0, float(epoch) / float(max(1, total_epochs - 1))) 

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1 - min_ratio) * cosine 

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: DiceBCELoss,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip_norm: float = 0.0,
) -> dict[str, float]:
    """Runs one full epoch: training if `optimizer` is given, validation otherwise.

    Training and validation shared ~90% identical iteration/accumulation logic
    as two near-duplicate functions; unifying them here makes that logic a
    single source of truth, so a future metric-bookkeeping fix to one path
    can't silently drift from the other.

    Loss/aux-loss accumulation happens as GPU-resident tensors (`loss_sum`
    etc.), synced to the host with a single `.item()` call at the very end --
    not three times per batch, which is what calling `.item()` on each of
    `loss`, `bce_loss`, `dice_loss` inside the loop would cost. During
    training, one sync per batch is still unavoidable for the fail-fast
    non-finite check below, since that branch decision has to happen on the
    host; validation has no such check and is sync-free per batch.
    """

    is_train = optimizer is not None 
    model.train(is_train)
    tracker = SegmentationMetricTracker()

    loss_sum = torch.zeros((), device=device)
    bce_sum = torch.zeros((), device=device)
    dice_sum = torch.zeros((), device=device)
    n_samples = 0

    grad_context = contextlib.nullcontext() if is_train else torch.no_grad()
    with grad_context:
        for images, masks in loader:
            batch_size = images.shape[0]
            images = images.to(device, non_blocking = True)
            masks = masks.to(device, non_blocking = True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                loss, bce_loss, dice_loss = criterion.forward_components(logits, masks)
            
            if is_train:
                if not torch.isfinite(loss): # one unavoidable sync: fail-fast decision
                    raise FloatingPointError(
                        f"Non-finite training loss encountered: total = {loss.item()}, "
                        f"bce={bce_loss.item()}, dice={dice_loss.item()}."
                    )
                scaler.scale(loss).backward()
                if grad_clip_norm > 0.0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            
            loss_sum += loss.detach() * batch_size
            bce_sum += bce_loss.detach() * batch_size
            dice_sum += dice_loss.detach() * batch_size
            n_samples += batch_size
            tracker.update(logits.detach(), masks)
    
    if n_samples == 0:
        raise RuntimeError(
            "Loader yielded 0 batches. For the train loader, check that "
            "len(train_dataset) >= batch_size (train_loader uses drop_last=True)."
        )

    metrics = tracker.compute()
    metrics.update(
        {
            "loss": (loss_sum / n_samples).item(),
            "bce_loss": (bce_sum / n_samples).item(),
            "dice_loss": (dice_sum / n_samples).item(),
        }
    )

    return metrics

def _atomic_write_json(path: Path, payload: Any) -> None:
    """Writes JSON via temp file + rename so crashes never corrupt history files."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)

def save_checkpoint(
    path: Path,
    model: HyperEdgeLMAUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    cfg: TrainConfig,
    state: dict[str, Any],
) -> None:

    """Saves a complete, self-describing checkpoint atomically.
    `state` carries the loop-local bookkeeping (epoch, best_val_dice,
    patience_best, epochs_no_improve, val_metrics, history) as one dict so
    the two call sites per epoch (best/last) share a single assembled
    payload rather than repeating an 11-argument call twice.
    """

    if model._reparameterized:
        raise RuntimeError("Refusing to save a reparameterized model as a training checkpoint.")
    
    payload = {
        **state,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": asdict(cfg),
        "is_reparameterized": False,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Executes the full training loop and returns the best run summary."""
    cfg.validate()
    seed_everything(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output_dir / "config.json", asdict(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = _resolve_amp(device, cfg.amp_dtype)
    use_grad_scaler = device.type == "cuda" and use_amp and amp_dtype == torch.float16

    logger.info(
        "Starting training on %s, (amp=%s, dtype=%s, seed=%d)",
        device, use_amp, amp_dtype, cfg.seed,
    )

    # Discard test_loader explicitly so test data can never touch training or model selection.
    train_loader, val_loader, _ = get_dataloaders(
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        val_split=cfg.val_split,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    model = HyperEdgeLMAUNet(
        in_channels=3,
        n_classes=1,
        backbone=cfg.backbone,
        pretrained=cfg.pretrained,
        decoder_attention=cfg.decoder_attention,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Initialized HyperEdgeLMAUnet (%s, decoder_attention=%s, trainable_param=%.2fM)",
        cfg.backbone, cfg.decoder_attention, n_params / 1e6
    )

    criterion = DiceBCELoss(
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        pos_weight=cfg.pos_weight,
    ).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=use_grad_scaler)

    start_epoch = 0
    best_val_dice = -1.0
    patience_best = -1.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if cfg.resume is not None:
        resume_path = Path(cfg.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        if ckpt.get("is_reparameterized", False):
            raise ValueError(
                f"Cannot resume training from reparameterized checkpoint: {resume_path}"
            )
        # A changed split would move training slices into validation.
        for key in ("seed", "val_split", "epochs", "warmup_epochs", "batch_size"):
            if ckpt["config"][key] != getattr(cfg, key):
                raise ValueError(f"Cannot resume: '{key}' differs from the checkpoint.")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        patience_best = float(ckpt.get("patience_best", best_val_dice))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        logger.info(
            "Resumed from %s at epoch %d (best_val_dice=%.4f)",
            resume_path, start_epoch, best_val_dice,
        )

    best_ckpt_path = output_dir / "best_model.pt"
    last_ckpt_path = output_dir / "last_model.pt"
    history_path = output_dir / "history.json"

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.perf_counter()

        enc_lr = next(g["lr"] for g in optimizer.param_groups if g["name"].startswith("encoder"))
        dec_lr = next(g["lr"] for g in optimizer.param_groups if g["name"].startswith("decoder"))

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip_norm=cfg.grad_clip_norm,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        scheduler.step()
        elapsed = time.perf_counter() - t0 


        val_dice = val_metrics["dice"]
        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice
        
        if val_dice > patience_best + cfg.min_delta:
            patience_best = val_dice
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        record = {
            "epoch": epoch + 1,
            "elapsed_sec": round(elapsed, 2),
            "encoder_lr": enc_lr,
            "decoder_lr": dec_lr,
            "train": train_metrics,
            "val": val_metrics,
            "is_best": is_best,
        }
        history.append(record)
        _atomic_write_json(history_path, history)

        checkpoint_state = {
            "epoch": epoch,
            "best_val_dice": best_val_dice,
            "patience_best": patience_best,
            "epochs_no_improve": epochs_no_improve,
            "val_metrics": val_metrics,
            "history": history,
        }

        if is_best:
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, scaler, cfg, checkpoint_state)
        save_checkpoint(last_ckpt_path, model, optimizer, scheduler, scaler, cfg, checkpoint_state)

        logger.info(
            "Epoch %03d/%03d (%.1fs) | lr=%.2e/%.2e | "
            "train_loss=%.4f (dice=%.4f) | "
            "val_loss=%.4f (dice=%.4f ± %.4f, iou=%.4f)%s",
            epoch + 1,
            cfg.epochs,
            elapsed,
            enc_lr,
            dec_lr,
            train_metrics["loss"],
            train_metrics["dice"],
            val_metrics["loss"],
            val_metrics["dice"],
            val_metrics["dice_std"],
            val_metrics["iou"],
            " [BEST]" if is_best else "",
        )

        if epochs_no_improve >= cfg.patience:
            logger.info(
                "Early stopping at %d (no val_dice > %.1e for %d epochs).",
                epoch + 1, cfg.min_delta, cfg.patience
            )
            break
    
    return {
        "best_val_dice": best_val_dice,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_path": str(history_path),
        "epochs_completed": len(history),
    }

def _parse_attention_tuple(raw: str) -> tuple[bool, bool, bool]:
    """Parses strings like '1,1,0' or 'true,true,false' into a 3-bool tuple."""
    tokens = [t.strip().lower() for t in raw.split(",")]
    if len(tokens) != 3:
        raise argparse.ArgumentTypeError(
            f"decoder-attention expects 3 comma seperated values (e.g '1,1,0'), got {raw!r}"
        )
    truthy = {"1", "true", "yes"}
    falsy = {"0", "false", "no"}

    parsed: list[bool] = []
    for tok in tokens:
        if tok in truthy:
            parsed.append(True)
        elif tok in falsy:
            parsed.append(False)
        else:
            raise argparse.ArgumentTypeError(f"Invalid boolean token {tok!r} in {raw!r}")
    return(parsed[0], parsed[1], parsed[2])



def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train HyperEdgeLMAUNet on BRISC 2025 MRI segmentation." 
    )
    parser.add_argument("--data-dir", type=str, required=True, help="Root containing train/ and test/")
    parser.add_argument("--output-dir", type=str, default=TrainConfig.output_dir)
    parser.add_argument("--backbone", type=str, default=TrainConfig.backbone)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights.")
    parser.add_argument(
        "--decoder-attention",
        type=_parse_attention_tuple,
        default=TrainConfig.decoder_attention,
        help="Per-stage (deepest->shallowest) attention toggle, e.g. '1,1,0' or '0,0,0'.",
    )
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--val-split", type=float, default=TrainConfig.val_split)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--encoder-lr-scale", type=float, default=TrainConfig.encoder_lr_scale)
    parser.add_argument("--min-lr-ratio", type=float, default=TrainConfig.min_lr_ratio)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--warmup-epochs", type=int, default=TrainConfig.warmup_epochs)
    parser.add_argument("--grad-clip-norm", type=float, default=TrainConfig.grad_clip_norm)
    parser.add_argument("--bce-weight", type=float, default=TrainConfig.bce_weight)
    parser.add_argument("--dice-weight", type=float, default=TrainConfig.dice_weight)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--min-delta", type=float, default=TrainConfig.min_delta)
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16", "none"), default=TrainConfig.amp_dtype)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--resume", type=str, default=None, help="path to last_model.pt to resume.")

    args = parser.parse_args()
    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        decoder_attention=args.decoder_attention,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
        lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        grad_clip_norm=args.grad_clip_norm,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        pos_weight=args.pos_weight,
        patience=args.patience,
        min_delta=args.min_delta,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
        resume=args.resume,
    )

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = parse_args()
    summary = train(cfg)
    logger.info("Training finished: %s", summary)


if __name__ == "__main__":
    main()





        


















