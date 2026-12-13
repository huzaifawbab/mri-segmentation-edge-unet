"""Unit tests for src/data/dataloader.py.

The central regression this file guards against: Albumentations >=2.0 keeps
its own internal RNG objects, decoupled from Python's/NumPy's global random
state. Seeding only the global state (the original, broken approach) silently
produces non-reproducible augmentations. These tests verify the ACTUAL
property that matters -- exact tensor equality across two independent full
runs -- not just "the code runs without crashing".
"""
import numpy as np
import cv2
import pytest
import torch

from src.data.dataloader import get_dataloaders


@pytest.fixture
def brisc_like_dataset(tmp_path):
    """Builds a small, realistic dummy BRISC-style dataset on disk."""
    rng = np.random.RandomState(0)
    for split, n in (("train", 40), ("test", 10)):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "masks").mkdir(parents=True)
        for i in range(n):
            img = rng.randint(0, 255, (300, 300, 3), dtype=np.uint8)
            mask = np.zeros((300, 300), dtype=np.uint8)
            x, y = rng.randint(50, 200, 2)
            mask[x : x + 60, y : y + 60] = 255
            cv2.imwrite(str(tmp_path / split / "images" / f"img_{i:03d}.png"), img)
            cv2.imwrite(str(tmp_path / split / "masks" / f"img_{i:03d}.png"), mask)
    return tmp_path


def _collect_batches(data_dir, num_workers, seed=123, n_batches=4):
    train_loader, _, _ = get_dataloaders(
        data_dir=data_dir, batch_size=4, val_split=0.2, num_workers=num_workers, seed=seed
    )
    out = []
    for i, (imgs, masks) in enumerate(train_loader):
        out.append((imgs.clone(), masks.clone()))
        if i >= n_batches - 1:
            break
    return out


def _assert_full_tensor_match(batches_a, batches_b):
    assert len(batches_a) == len(batches_b)
    for (img_a, mask_a), (img_b, mask_b) in zip(batches_a, batches_b):
        assert torch.equal(img_a, img_b), "image tensors diverged across two runs with the same seed"
        assert torch.equal(mask_a, mask_b), "mask tensors diverged across two runs with the same seed"


def test_determinism_single_process(brisc_like_dataset):
    """num_workers=0: same seed must reproduce bit-identical batches."""
    run_a = _collect_batches(brisc_like_dataset, num_workers=0)
    run_b = _collect_batches(brisc_like_dataset, num_workers=0)
    _assert_full_tensor_match(run_a, run_b)


def test_determinism_multiprocessing(brisc_like_dataset):
    """num_workers>0: this is the regression test for the original bug --
    seeding only global random/numpy state does NOT make Albumentations'
    augmentations reproducible, because each worker rebuilds its transform
    with an explicit seed= via _reseed_train_worker. Without that fix, this
    test would fail intermittently (or always, depending on worker count).
    """
    run_a = _collect_batches(brisc_like_dataset, num_workers=2)
    run_b = _collect_batches(brisc_like_dataset, num_workers=2)
    _assert_full_tensor_match(run_a, run_b)


def test_different_seeds_produce_different_augmentations(brisc_like_dataset):
    """Sanity check in the other direction: determinism must not come from
    augmentation being accidentally disabled or constant.
    """
    run_a = _collect_batches(brisc_like_dataset, num_workers=0, seed=1)
    run_b = _collect_batches(brisc_like_dataset, num_workers=0, seed=2)
    any_different = any(
        not torch.equal(a_img, b_img) for (a_img, _), (b_img, _) in zip(run_a, run_b)
    )
    assert any_different, "different seeds produced identical batches -- augmentation may be a no-op"


def test_val_loader_has_no_randomized_augmentation(brisc_like_dataset):
    """val/test transforms have no randomized components, so val batches
    should be identical across runs regardless of num_workers.
    """
    _, val_loader_a, _ = get_dataloaders(brisc_like_dataset, batch_size=4, val_split=0.2, num_workers=0, seed=5)
    _, val_loader_b, _ = get_dataloaders(brisc_like_dataset, batch_size=4, val_split=0.2, num_workers=0, seed=5)
    for (img_a, mask_a), (img_b, mask_b) in zip(val_loader_a, val_loader_b):
        assert torch.equal(img_a, img_b)
        assert torch.equal(mask_a, mask_b)


def test_val_split_bounds_rejected(brisc_like_dataset):
    for bad_split in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            get_dataloaders(brisc_like_dataset, val_split=bad_split)


def test_val_split_producing_empty_split_rejected(brisc_like_dataset):
    # 40 train images, val_split so small that int(40 * split) == 0
    with pytest.raises(ValueError):
        get_dataloaders(brisc_like_dataset, val_split=0.01)


def test_dataset_sizes_match_expected_split(brisc_like_dataset):
    train_loader, val_loader, test_loader = get_dataloaders(
        brisc_like_dataset, batch_size=4, val_split=0.2, num_workers=0, seed=42
    )
    assert len(train_loader.dataset) == 32  # 40 * 0.8
    assert len(val_loader.dataset) == 8     # 40 * 0.2
    assert len(test_loader.dataset) == 10


def test_worker_init_fn_is_picklable():
    """Regression test for the lambda-pickling crash under spawn/forkserver
    (the default multiprocessing start method on Windows/macOS, and on
    Linux from Python 3.14+). A lambda-based worker_init_fn would fail
    this import-time pickle check; the real one is a plain top-level
    function and must pass it.
    """
    import pickle
    from src.data.dataloader import _reseed_train_worker
    pickle.dumps(_reseed_train_worker)  # raises PicklingError if this regresses
