import os, cv2, torch, numpy as np 
from torch.utils.data import Dataset
import albumentations as A 
from albumentations.pytorch import ToTensorV2

class BRISCDataset(Dataset):
    """Pytorch Dataset from BRISC 2025 2D MRI Brain Tumor Segmentation"""
    def __init__(self, images_dir, masks_dir, transform=None):
        if transform is None:
            raise ValueError("transform is required — pass get_transforms('train'/'val')")
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        #Dynamically load valid Image files
        self.image_filenames = [f for f in sorted(os.listdir(images_dir)) if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

    def __len__(self):
        return len(self.image_filenames)
    
    def __getitem__(self, idx):
        filename = self.image_filenames[idx]
        img_path = os.path.join(self.images_dir, filename)
        mask_path = os.path.join(self.masks_dir, filename)

        #! (Load Image for PyTorch)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to read Image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        #2 Load Mask as GreyScale and Binarize (0,1) for Binary Cross Entropy Loss
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        mask = (mask > 127).astype(np.float32)

        #3 Apply Concurrent  Augmentations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        if not torch.is_tensor(mask):
            mask = torch.tensor(mask, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        
        mask = (mask > 0.5).float()

        
        return image, mask 
        
def get_transforms(phase="train"):
    """Returns Albumentations transform pipeline based on phase."""
    if phase == "train":
        return A.Compose([
            A.Resize(256, 256, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
            A.ElasticTransform(alpha=35, sigma=6, p=0.2, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST), # Medical standard, Study in detail about it later
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
            ])
    else:
        return A.Compose([
            A.Resize(256, 256, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
