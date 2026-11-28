from pathlib import Path
import json

import numpy as np
import pandas as pd
import rasterio
import torch

from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "dataset" / "splits"

NORMALIZATION_PATH = (
    ROOT
    / "dataset"
    / "normalization"
    / "normalization.json"
)


# Zero-based channel indices
# Band ordering is provisional until formally verified.
BAND_CONFIGS = {
    "rgb": [3, 2, 1],

    "rgb_nir": [3, 2, 1, 7],

    "rgb_nir_swir": [3, 2, 1, 7, 10, 11],

    "surface_bands": [
        1, 2, 3, 4, 5,
        6, 7, 10, 11, 12
    ],

    "all": list(range(13)),

    "no_re_nir": [0, 1, 2, 3, 8, 9, 10, 11],

    "no_swir": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12],

    "rgb_noise": [3, 2, 1]
}


def get_input_channels(bands):
    if bands == "rgb_noise":
        return 13

    return len(BAND_CONFIGS[bands])


class EuroSATDataset(Dataset):

    def __init__(
        self,
        split="train",
        bands="all",
        augment=False
    ):

        if split not in ["train", "val", "test"]:
            raise ValueError("Invalid dataset split")

        if bands not in BAND_CONFIGS:
            raise ValueError("Invalid band configuration")

        self.data = pd.read_csv(
            SPLIT_PATH / f"{split}.csv"
        )

        self.band_indices = BAND_CONFIGS[bands]
        self.bands = bands
        self.split = split

        self.augment = augment and split == "train"

        with open(NORMALIZATION_PATH, "r") as f:
            stats = json.load(f)

        mean = np.array(
            stats["mean"],
            dtype=np.float32
        )

        std = np.array(
            stats["std"],
            dtype=np.float32
        )

        self.mean = mean[
            self.band_indices
        ].reshape(-1, 1, 1)

        self.std = std[
            self.band_indices
        ].reshape(-1, 1, 1)


    def __len__(self):
        return len(self.data)


    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = ROOT / row["image_path"]

        label = int(row["label"])

        # Read multispectral image
        with rasterio.open(image_path) as src:

            image = src.read(
                indexes=[
                    i + 1 for i in self.band_indices
                ]
            ).astype(np.float32)

        # Channel-wise standardization
        image = (image - self.mean) / self.std

        # Convert NumPy array to PyTorch tensor
        image = torch.from_numpy(image)

        # Training-only augmentation
        if self.augment:

            # Horizontal flip
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])

            # Vertical flip
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[1])

            # Random 90-degree rotation
            k = torch.randint(0, 4, (1,)).item()

            image = torch.rot90(
                image,
                k=k,
                dims=[1, 2]
            )

        # Synthetic noise control experiment
        if self.bands == "rgb_noise":

            noise_shape = (
                10,
                image.shape[1],
                image.shape[2]
            )

            if self.split == "train":

                # Generate fresh noise on every access
                noise = torch.randn(
                    noise_shape,
                    dtype=image.dtype
                )

            else:

                # Reproducible validation and test noise
                split_seed = {
                    "val": 1000000,
                    "test": 2000000
                }[self.split]

                generator = torch.Generator()
                generator.manual_seed(
                    split_seed + int(index)
                )

                noise = torch.randn(
                    noise_shape,
                    generator=generator,
                    dtype=image.dtype
                )

            image = torch.cat(
                [image, noise],
                dim=0
            )

        return image.contiguous(), label

def get_dataloaders(
    bands="all",
    batch_size=64,
    num_workers=4,
    seed=42
):

    train_dataset = EuroSATDataset(
        split="train",
        bands=bands,
        augment=True
    )

    val_dataset = EuroSATDataset(
        split="val",
        bands=bands,
        augment=False
    )

    test_dataset = EuroSATDataset(
        split="test",
        bands=bands,
        augment=False
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_options
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options
    )

    return train_loader, val_loader, test_loader