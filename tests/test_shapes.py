import torch, cv2, pytest, numpy as np 
from src.data.dataset import BRISCDataset, get_transforms

def test_dataset_shapes(tmp_path):
    """Validates that the Dataloader outputs exact [3, 256, 256] and [1, 256, 256] tensors"""

    #Setup dummy data directories
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir()
    masks_dir.mkdir()

    #Create Dummy MRI image and Mask
    dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)
    dummy_mask = np.zeros((512, 512), dtype=np.uint8)
    dummy_mask[100:300, 100:300] = 255
    cv2.imwrite(str(images_dir/ "test_001.png"), dummy_img)
    cv2.imwrite(str(masks_dir/ "test_001.png"), dummy_mask)

    #initialize dataset
    dataset = BRISCDataset(
        images_dir=str(images_dir),
        masks_dir=str(masks_dir),
        transform=get_transforms(phase="train")
    )

    image, mask = dataset[0]

    #Assert correct tensor dimensions
    assert image.shape == torch.Size([3, 256, 256]), f"Expected image shape [3, 256, 256], got {image.shape}"
    assert mask.shape == torch.Size([1, 256, 256]), f"Expected mask shape [1, 256, 256], got {mask.shape}"
    assert image.dtype == torch.float32
    assert mask.dtype == torch.float32
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
    assert mask.sum() > 0


