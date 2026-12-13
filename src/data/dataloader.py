"""Deterministic DataLoader factory for the BRISC 2025 dataset."""
import logging
from pathlib import Path 
from typing import Tuple, Union 

import torch 
from torch.utils.data import DataLoader, Subset, get_worker_info

from src.data.dataset import BRISCDataset, get_transforms

logger = logging.getLogger(__name__)

def _reseed_train_worker(worker_id: int) -> None:
    """Give each training worker its own reproducible augmentation seed.

    Albumentations >=2.0 ignores global RNG state, so the transform is
    rebuilt with an explicit seed. PyTorch derives `info.seed` from the
    DataLoader's `generator`. Must stay a top-level function so it can be
    pickled under the "spawn" and "forkserver" start methods.
    """
    info = get_worker_info()
    worker_seed = info.seed % 2**32
    info.dataset.dataset.transform = get_transforms("train", seed=worker_seed)

def get_dataloaders(
    data_dir: Union[str, Path],
    batch_size: int = 16,
    val_split: float = 0.15,
    num_workers: int = 2,
    seed: int = 42,

) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Builds (train_loader, val_loader, test_loader) with zero augmentation
    leakage between train and val, and verified run-to-run reproducibility
    (train/val split AND augmentation sequence) given the same seed.

    Expects:
        data_dir/
            train/{images, masks}
            test/{images, masks}
    """

    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be in (0, 1), got {val_split}")

    data_dir = Path(data_dir)
    train_image_dir = data_dir / "train" / "images"
    train_mask_dir = data_dir / "train" / "masks"
    test_image_dir = data_dir / "test" / "images"
    test_mask_dir = data_dir / "test" / "masks"

    # Instantiate train and val separately from train/ so each locks in its own
    # transform at construction (preventing train augmentations from leaking into val).
    # Scanning filenames twice is negligible since images are decoded lazily in __getitem__.
    train_full = BRISCDataset(train_image_dir, train_mask_dir, transform=get_transforms("train", seed=seed))
    val_full = BRISCDataset(train_image_dir, train_mask_dir, transform=get_transforms("val"))
    test_dataset = BRISCDataset(test_image_dir, test_mask_dir, transform=get_transforms("val"))

    # Deterministic train/val index split
    n_total = len(train_full)
    n_val = int(n_total * val_split)
    if n_val == 0 or n_val == n_total:
        raise ValueError(
            f"val_split={val_split} on {n_total} samples produced an empty "
            f"train or val split (n_val={n_val}). Use a larger dataset or a "
            "val_split further from 0 or 1"
        )
    
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=rng).tolist()
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_dataset = Subset(train_full, train_indices)
    val_dataset =  Subset(val_full, val_indices)

    logger.info(
        "BRISC dataloaders: %d train / %d val / %d test samples (val_split=%.2f, seed=%d)",
        len(train_dataset), len(val_dataset), len(test_dataset), val_split, seed,
    )

    pin_memory = torch.cuda.is_available()
    shuffle_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        worker_init_fn=_reseed_train_worker if num_workers > 0 else None,
        generator=shuffle_generator,
        persistent_workers=num_workers > 0,


    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )


    return train_loader, val_loader, test_loader





    
    
