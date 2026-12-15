"""Test-set evaluation, BRISC per-tumor breakdown, and edge benchmarking.

Designed to pair directly with checkpoints produced by `src/train.py`:
- Auto-restores architecture config (`backbone`, `decoder_attention`) from the
  checkpoint so main runs and ablations cannot be evaluated with mismatched flags.
- Evaluates strictly on the untouched BRISC `test/` split by default (with an
  optional `--split val` mode that replays the exact training seed/val_split).
- Computes unbiased per-sample binary metrics (Dice, IoU, Precision, Recall)
  plus BRISC-style per-tumor-type grouping (`glioma`, `meningioma`, `pituitary`),
  Macro mIoU, and Weighted mIoU.
- Benchmarks Params, GFLOPs, latency (mean/median/p95 ms & FPS), and peak VRAM
  both BEFORE and AFTER `model.reparameterize()`, verifying numerical logit
  equivalence across structural fusion.
- Exports atomic `eval_results.json`, `per_sample_metrics.csv` (for automated
  best/median/worst case selection in `src/visualize.py`), and an optional
  fused inference checkpoint (`--save-fused-checkpoint`).
"""

import argparse
import csv
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.dataloader import get_dataloaders
from src.data.dataset import BRISCDataset, get_transforms
from src.training.losses import compute_per_sample_metrics
from src.models.repvit_unet import HyperEdgeLMAUNet

logger = logging.getLogger(__name__)

_BRISC_TUMOR_TOKENS = {
    "gl": "glioma",
    "me": "meningioma",
    "pi": "pituitary",
}


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)


def _atomic_write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]
) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def _resolve_amp(device: torch.device, amp_dtype: str) -> Tuple[bool, torch.dtype]:
    if amp_dtype == "none" or device.type != "cuda":
        return False, torch.float32
    if amp_dtype == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        logger.warning("bf16 not supported on this GPU; falling back to fp16.")
        return True, torch.float16
    return True, torch.float16


def _extract_filenames(dataset: Dataset) -> List[str]:
    """Extracts ordered filenames from either BRISCDataset or Subset(BRISCDataset)."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        if not hasattr(base, "image_filenames"):
            raise AttributeError("Underlying dataset does not expose `image_filenames`.")
        return [base.image_filenames[i] for i in dataset.indices]
    if hasattr(dataset, "image_filenames"):
        return list(dataset.image_filenames)
    raise AttributeError("Dataset does not expose `image_filenames`.")


def parse_brisc_tumor_type(filename: str) -> str:
    """Parses tumor class from BRISC filename tokens (e.g. `..._gl_ax_t1.jpg`).

    Falls back to `'unknown'` on non-BRISC filenames so synthetic tests still run.
    """
    tokens = Path(filename).stem.lower().split("_")
    for token in tokens:
        if token in _BRISC_TUMOR_TOKENS:
            return _BRISC_TUMOR_TOKENS[token]
    return "unknown"


def _build_eval_loader(
    data_dir: Path,
    split: str,
    batch_size: int,
    num_workers: int,
    val_split: float,
    seed: int,
) -> DataLoader:
    """Builds a strictly non-shuffled evaluation DataLoader for `test` or `val`."""
    if split == "test":
        test_dataset = BRISCDataset(
            data_dir / "test" / "images",
            data_dir / "test" / "masks",
            transform=get_transforms("val"),
        )
        return DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            persistent_workers=num_workers > 0,
        )

    if split == "val":
        _, val_loader, _ = get_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            val_split=val_split,
            num_workers=num_workers,
            seed=seed,
        )
        return val_loader

    raise ValueError(f"split must be 'test' or 'val', got {split!r}")


def _summarize_metrics(
    dice: torch.Tensor,
    iou: torch.Tensor,
    precision: torch.Tensor,
    recall: torch.Tensor,
) -> Dict[str, float]:
    """Computes mean and unbiased std for a slice subset."""
    def _ms(v: torch.Tensor) -> Tuple[float, float]:
        mean = v.mean().item()
        std = v.std(unbiased=True).item() if v.numel() > 1 else 0.0
        return mean, std

    d_m, d_s = _ms(dice)
    i_m, i_s = _ms(iou)
    p_m, p_s = _ms(precision)
    r_m, r_s = _ms(recall)

    return {
        "n_samples": int(dice.numel()),
        "dice": d_m,
        "dice_std": d_s,
        "iou": i_m,
        "iou_std": i_s,
        "precision": p_m,
        "precision_std": p_s,
        "recall": r_m,
        "recall_std": r_s,
    }


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Runs one full pass over `loader` and aggregates overall + per-tumor metrics."""
    model.eval()
    filenames = _extract_filenames(loader.dataset)

    dice_chunks: List[torch.Tensor] = []
    iou_chunks: List[torch.Tensor] = []
    prec_chunks: List[torch.Tensor] = []
    rec_chunks: List[torch.Tensor] = []

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)

        batch = compute_per_sample_metrics(logits, masks, threshold=threshold)
        dice_chunks.append(batch["dice"].cpu())
        iou_chunks.append(batch["iou"].cpu())
        prec_chunks.append(batch["precision"].cpu())
        rec_chunks.append(batch["recall"].cpu())

    dice = torch.cat(dice_chunks)
    iou = torch.cat(iou_chunks)
    precision = torch.cat(prec_chunks)
    recall = torch.cat(rec_chunks)

    if dice.numel() != len(filenames):
        raise RuntimeError(
            f"Prediction count ({dice.numel()}) != dataset filename count ({len(filenames)}). "
            "Ensure evaluation DataLoader uses shuffle=False and drop_last=False."
        )

    tumor_types = [parse_brisc_tumor_type(f) for f in filenames]
    unknown_frac = tumor_types.count("unknown") / len(tumor_types) if tumor_types else 0.0
    if unknown_frac > 0.05:
        logger.warning(
            "%.1f%% of samples (%d/%d) did not match any known BRISC tumor-type "
            "token (%s) and were bucketed as 'unknown' -- excluded from "
            "brisc_benchmark. If this is real BRISC data, the 'me'/'pi' tokens "
            "in _BRISC_TUMOR_TOKENS may not match the actual filename convention "
            "(only 'gl' is confirmed directly from the BRISC paper's own example "
            "filename; 'me'/'pi' are inferred by pattern, not verified).",
            unknown_frac * 100, tumor_types.count("unknown"), len(tumor_types),
            sorted(_BRISC_TUMOR_TOKENS.keys()),
        )

    per_sample_rows: List[Dict[str, Any]] = [
        {
            "filename": fname,
            "tumor_type": ttype,
            "dice": round(dice[i].item(), 6),
            "iou": round(iou[i].item(), 6),
            "precision": round(precision[i].item(), 6),
            "recall": round(recall[i].item(), 6),
        }
        for i, (fname, ttype) in enumerate(zip(filenames, tumor_types))
    ]

    overall = _summarize_metrics(dice, iou, precision, recall)

    per_tumor: Dict[str, Dict[str, float]] = {}
    ordered_groups = ["glioma", "meningioma", "pituitary"]
    extra_groups = sorted(set(tumor_types) - set(ordered_groups))
    for group in ordered_groups + extra_groups:
        idx = [i for i, t in enumerate(tumor_types) if t == group]
        if not idx:
            continue
        idx_t = torch.tensor(idx, dtype=torch.long)
        per_tumor[group] = _summarize_metrics(
            dice[idx_t], iou[idx_t], precision[idx_t], recall[idx_t]
        )

    known_groups = [g for g in ordered_groups if g in per_tumor]
    summary: Dict[str, Any] = {
        "overall": overall,
        "per_tumor_type": per_tumor,
    }
    if known_groups:
        total_known = sum(per_tumor[g]["n_samples"] for g in known_groups)
        summary["brisc_benchmark"] = {
            "macro_dice": float(np.mean([per_tumor[g]["dice"] for g in known_groups])),
            "macro_miou": float(np.mean([per_tumor[g]["iou"] for g in known_groups])),
            "weighted_dice": sum(
                per_tumor[g]["dice"] * per_tumor[g]["n_samples"] for g in known_groups
            )
            / total_known,
            "weighted_miou": sum(
                per_tumor[g]["iou"] * per_tumor[g]["n_samples"] for g in known_groups
            )
            / total_known,
        }

    return summary, per_sample_rows


@torch.no_grad()
def measure_gflops(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int],
    device: torch.device,
) -> Optional[float]:
    """Measures single-forward GFLOPs (2 * GMACs) via PyTorch's FlopCounterMode."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        logger.warning("torch.utils.flop_counter unavailable; skipping GFLOPs count.")
        return None

    model.eval()
    dummy = torch.randn(input_shape, device=device, dtype=torch.float32)
    try:
        with FlopCounterMode(display=False) as counter:
            _ = model(dummy)
        return counter.get_total_flops() / 1e9
    except Exception as exc:
        logger.warning("FlopCounterMode failed (%s); GFLOPs recorded as None.", exc)
        return None


@torch.no_grad()
def benchmark_efficiency(
    model: nn.Module,
    device: torch.device,
    img_size: int = 256,
    batch_size: int = 1,
    warmup: int = 20,
    runs: int = 100,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Benchmarks Params, GFLOPs, inference latency (ms), FPS, and peak VRAM."""
    model.eval()
    input_shape = (batch_size, 3, img_size, img_size)
    dummy = torch.randn(input_shape, device=device, dtype=torch.float32)

    total_params = sum(p.numel() for p in model.parameters())
    gflops_bs1 = measure_gflops(model, (1, 3, img_size, img_size), device)

    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _ = model(dummy)

    timings_ms: List[float] = []
    peak_vram_mb: Optional[float] = None

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(runs):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _ = model(dummy)
            end_ev.record()
            torch.cuda.synchronize(device)
            timings_ms.append(start_ev.elapsed_time(end_ev))
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))

    return {
        "device": str(device),
        "batch_size": batch_size,
        "img_size": img_size,
        "amp": use_amp,
        "params": total_params,
        "params_m": round(total_params / 1e6, 4),
        "gflops_bs1": round(gflops_bs1, 4) if gflops_bs1 is not None else None,
        "gmacs_bs1": round(gflops_bs1 / 2.0, 4) if gflops_bs1 is not None else None,
        "latency_mean_ms": round(mean_ms, 3),
        "latency_median_ms": round(median_ms, 3),
        "latency_p95_ms": round(p95_ms, 3),
        "fps": round((1000.0 * batch_size) / mean_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
    }


@torch.no_grad()
def _verify_fusion_equivalence(
    model: HyperEdgeLMAUNet,
    probe_input: torch.Tensor,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """Verifies logit invariance across `model.reparameterize()` in pure fp32."""
    model.eval()
    probe_fp32 = probe_input.float()
    logits_before = model(probe_fp32).float()

    model.reparameterize()
    logits_after = model(probe_fp32).float()

    abs_diff = (logits_before - logits_after).abs()
    max_diff = abs_diff.max().item()
    mean_diff = abs_diff.mean().item()
    passed = max_diff <= tol

    if not passed:
        logger.warning(
            "Reparameterization max_abs_diff=%.6e exceeded tolerance %.1e!",
            max_diff, tol,
        )
    else:
        logger.info(
            "Reparameterization verified: max_abs_diff=%.3e, mean_abs_diff=%.3e",
            max_diff, mean_diff,
        )

    return {
        "max_abs_logit_diff": max_diff,
        "mean_abs_logit_diff": mean_diff,
        "tolerance": tol,
        "passed": passed,
    }


def _log_report(results: Dict[str, Any]) -> None:
    ov = results["metrics"]["overall"]
    logger.info(
        "OVERALL (%d slices) | Dice: %.4f ± %.4f | IoU: %.4f ± %.4f | "
        "Prec: %.4f | Rec: %.4f",
        ov["n_samples"], ov["dice"], ov["dice_std"], ov["iou"], ov["iou_std"],
        ov["precision"], ov["recall"],
    )

    for ttype, stats in results["metrics"]["per_tumor_type"].items():
        logger.info(
            "  %-11s (n=%4d) | Dice: %.4f ± %.4f | IoU: %.4f ± %.4f | "
            "Prec: %.4f | Rec: %.4f",
            ttype, stats["n_samples"], stats["dice"], stats["dice_std"],
            stats["iou"], stats["iou_std"], stats["precision"], stats["recall"],
        )

    if "brisc_benchmark" in results["metrics"]:
        bm = results["metrics"]["brisc_benchmark"]
        logger.info(
            "BRISC SUMMARY | Macro mIoU: %.4f | Weighted mIoU: %.4f | Weighted Dice: %.4f",
            bm["macro_miou"], bm["weighted_miou"], bm["weighted_dice"],
        )

    bench = results["efficiency"]
    for stage in ("unfused", "reparameterized", "reparameterized_cpu"):
        if stage in bench:
            b = bench[stage]
            logger.info(
                "BENCHMARK [%s] (%s, bs=%d) | Params: %.2fM | GFLOPs: %s | "
                "Median: %.2f ms (p95: %.2f ms) | FPS: %.1f | VRAM: %s MB",
                stage, b["device"], b["batch_size"], b["params_m"],
                b["gflops_bs1"], b["latency_median_ms"], b["latency_p95_ms"],
                b["fps"], b["peak_vram_mb"],
            )


def _validate_args(args: argparse.Namespace) -> None:
    """Fails loudly on invalid CLI values, matching TrainConfig.validate()'s
    standard in src/train.py rather than letting a bad value surface later
    as a confusing downstream error.
    """
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError(f"--threshold must be in [0, 1], got {args.threshold}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.bench_batch_size < 1:
        raise ValueError(f"--bench-batch-size must be >= 1, got {args.bench_batch_size}")
    if args.bench_warmup < 0:
        raise ValueError(f"--bench-warmup must be >= 0, got {args.bench_warmup}")
    if args.bench_runs < 1:
        raise ValueError(f"--bench-runs must be >= 1, got {args.bench_runs}")
    if args.num_workers < 0:
        raise ValueError(f"--num-workers must be >= 0, got {args.num_workers}")


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    _validate_args(args)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent / f"eval_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp, amp_dtype = _resolve_amp(device, args.amp_dtype)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    ckpt_cfg: Dict[str, Any] = ckpt.get("config", {})

    backbone = args.backbone or ckpt_cfg.get("backbone", "repvit_m0_9.dist_450e_in1k")
    raw_attn = ckpt_cfg.get("decoder_attention", (True, True, False))
    decoder_attention = tuple(bool(x) for x in raw_attn)
    val_split = float(ckpt_cfg.get("val_split", 0.15))
    seed = int(ckpt_cfg.get("seed", 42))
    already_fused = bool(ckpt.get("is_reparameterized", False))

    model = HyperEdgeLMAUNet(
        in_channels=3,
        n_classes=1,
        backbone=backbone,
        pretrained=False,
        decoder_attention=decoder_attention,
    ).to(device)

    if already_fused:
        model.reparameterize()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info(
        "Loaded %s (epoch=%s, backbone=%s, decoder_attention=%s, already_fused=%s)",
        ckpt_path, ckpt.get("epoch", "?"), backbone, decoder_attention, already_fused,
    )

    loader = _build_eval_loader(
        data_dir=Path(args.data_dir),
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=val_split,
        seed=seed,
    )

    probe_images, _ = next(iter(loader))
    probe_images = probe_images[: min(4, probe_images.shape[0])].to(device)

    efficiency: Dict[str, Any] = {}
    fusion_check: Optional[Dict[str, Any]] = None

    if not already_fused:
        efficiency["unfused"] = benchmark_efficiency(
            model=model,
            device=device,
            batch_size=args.bench_batch_size,
            warmup=args.bench_warmup,
            runs=args.bench_runs,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        fusion_check = _verify_fusion_equivalence(model, probe_images)
    else:
        logger.warning(
            "Checkpoint is already reparameterized; skipping unfused benchmark & diff check."
        )

    metrics, per_sample_rows = evaluate_dataset(
        model=model,
        loader=loader,
        device=device,
        threshold=args.threshold,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )

    efficiency["reparameterized"] = benchmark_efficiency(
        model=model,
        device=device,
        batch_size=args.bench_batch_size,
        warmup=args.bench_warmup,
        runs=args.bench_runs,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )

    if args.benchmark_cpu and device.type != "cpu":
        model_cpu = model.to("cpu")
        efficiency["reparameterized_cpu"] = benchmark_efficiency(
            model=model_cpu,
            device=torch.device("cpu"),
            batch_size=1,
            warmup=min(10, args.bench_warmup),
            runs=min(50, args.bench_runs),
            use_amp=False,
            amp_dtype=torch.float32,
        )
        model.to(device)

    if args.save_fused_checkpoint:
        fused_path = output_dir / "fused_model.pt"
        fused_payload = {
            "epoch": ckpt.get("epoch"),
            "model_state_dict": model.state_dict(),
            "config": ckpt_cfg,
            "eval_metrics": metrics,
            "is_reparameterized": True,
        }
        tmp_path = fused_path.with_suffix(".pt.tmp")
        torch.save(fused_payload, tmp_path)
        tmp_path.replace(fused_path)
        logger.info("Saved fused inference checkpoint to %s", fused_path)

    results: Dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "threshold": args.threshold,
        "backbone": backbone,
        "decoder_attention": list(decoder_attention),
        "metrics": metrics,
        "fusion_verification": fusion_check,
        "efficiency": efficiency,
    }

    _atomic_write_json(output_dir / "eval_results.json", results)
    _atomic_write_csv(
        output_dir / "per_sample_metrics.csv",
        fieldnames=("filename", "tumor_type", "dice", "iou", "precision", "recall"),
        rows=per_sample_rows,
    )

    _log_report(results)
    logger.info("Saved evaluation artifacts to %s", output_dir)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate HyperEdgeLMAUNet on BRISC 2025 with edge benchmarking."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt.")
    parser.add_argument("--data-dir", type=str, required=True, help="Root containing train/ and test/.")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None, help="Optional override of checkpoint backbone.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None, help="e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--amp-dtype", choices=("none", "fp16", "bf16"), default="none")
    parser.add_argument("--bench-batch-size", type=int, default=1, help="Batch size for edge latency timing.")
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-runs", type=int, default=100)
    parser.add_argument(
        "--benchmark-cpu",
        action="store_true",
        help="Also benchmark batch=1 fp32 CPU latency after reparameterization.",
    )
    parser.add_argument(
        "--save-fused-checkpoint",
        action="store_true",
        help="Export reparameterized deployment weights to fused_model.pt.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
