"""PyTorch Dataset and Albumentations pipelines for BRISC 2025 2D MRI
brain tumor segmentation."""

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch 
from torch.utils.data import Dataset
import albumentations as A 
from albumentations.pytorch import ToTensorV2

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

class BRISCDataset(Dataset):
    """PyTorch Dataset for BRISC 2025 2D MRI brain tumor segmentation.

    Expects `images_dir` and `masks_dir` to contain files with matching
    filenames (img.jpg -> img.png). Every image is required
    to have a corresponding mask file; this is verified eagerly at
    construction time (not lazily per-sample), so a missing or mismatched
    file surfaces immediately at startup rather than hours into training
    on whichever epoch first samples that index.
    """
    def __init__(
        self, 
        images_dir: Union[str, Path], 
        masks_dir: Union[str, Path], 
        transform: A.Compose
        ):
        if transform is None:
            raise ValueError("transform is required — pass get_transforms('train'/'val')")

        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform
        
        #Dynamically load valid Image files
        self.image_filenames = sorted(
            f for f in os.listdir(self.images_dir) if f.lower().endswith(_IMAGE_EXTENSIONS)
            )
        if not self.image_filenames:
            raise FileNotFoundError(f"No Image file found in {self.images_dir}")
        
        self.pairs = self._build_and_validate_mask_pairs()

    def _build_and_validate_mask_pairs(self) -> list[Tuple[Path, Path]]:
        """Maps each image to its mask by filename stem, failing loudly on
        missing or duplicate-stem masks."""
        mask_by_stem: dict[str, Path] = {}
        for f in sorted(os.listdir(self.masks_dir)):
            if not f.lower().endswith(_IMAGE_EXTENSIONS):
                continue
            stem = Path(f).stem
            if stem in mask_by_stem:
                raise ValueError(
                    f"Duplicate mask stem '{stem}' in {self.masks_dir}: "
                    f"{mask_by_stem[stem].name} and {f}"
                )
            mask_by_stem[stem] = self.masks_dir / f 

        pairs: list[Tuple[Path, Path]] = []
        missing: list[str] = []
        for f in self.image_filenames:
            stem = Path(f).stem
            if stem not in mask_by_stem:
                missing.append(f)
            else:
                pairs.append((self.images_dir / f, mask_by_stem[stem]))
        
        if missing:
            preview = ",".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise FileNotFoundError(
                f"{len(missing)} image(s) in {self.images_dir} have no matching "
                f"mask stem in {self.masks_dir}: {preview}{more}"
            )
        return pairs



    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx: int) ->Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]

        #! (Load Image for PyTorch)
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Failed to read Image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        #2 Load Mask as GreyScale and Binarize (0,1) for Binary Cross Entropy Loss
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        mask = (mask > 127).astype(np.float32)

        #3 Apply Concurrent  Augmentations
        augmented = self.transform(image=image, mask=mask)
        image, mask = augmented['image'], augmented['mask']
        

        if not torch.is_tensor(mask):
            mask = torch.tensor(mask, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        
        # Safety net: keeps mask values strictly 0 or 1.
        # Current transforms use nearest-neighbor interpolation, so they don't blur
        # edges into decimals right now. We keep this zero-cost check so that if a
        # new augmentation is added later without nearest-neighbor settings,
        # blurry decimal values automatically snap back to clean 0s and 1s.
        mask = (mask > 0.5).float()

        
        return image, mask 
        
def get_transforms(phase: str = "train", seed: Optional[int] = None) -> A.Compose:
    """Returns Albumentations transform pipeline based on given phase.
       Args:
            phase: "train" (augmented) or "val" (resize/normalize only; also used
                for test). Raises ValueError on typos so training never silently
                runs without augmentations.
            seed: Random seed for Albumentations' internal RNG (required in v2.0+
                since global numpy/random seeds don't control it). Has no effect on
                "val", but keeps the function signature consistent.
    """
    if phase == "train":
        return A.Compose(
            [
                A.Resize(256, 256, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
                A.HorizontalFlip(p=0.5),
                A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
                A.ElasticTransform(alpha=35, sigma=6, p=0.2, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST), # Medical standard, Study in detail about it later
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ],
            seed=seed,           
        )
    if phase == "val":
        return A.Compose(
            [
                A.Resize(256, 256, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ],
            seed=seed,
        )
    raise ValueError(f"phase must be 'train' or 'val', got {phase!r}")
