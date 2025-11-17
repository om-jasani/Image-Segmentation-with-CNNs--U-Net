import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import cv2
import os

# Define a single, consistent size for all images and masks
TARGET_SIZE = (256, 256)  # (Width, Height)


def read_xray(path):
    """Reads and preprocesses an X-ray image."""
    if not isinstance(path, str):
        raise TypeError(f"Image path must be a string, but got {type(path)}")

    xray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if xray is None:
        raise FileNotFoundError(f"Could not read image file at: {path}")

    # Resize the image to the target size
    xray = cv2.resize(xray, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    xray = xray.astype(np.float32) / 255.0
    xray = xray.reshape((1, *xray.shape))  # 1, H, W
    return xray


def read_mask(path):
    """Reads and preprocesses a segmentation mask."""
    if not isinstance(path, str):
        raise TypeError(f"Mask path must be a string, but got {type(path)}")

    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask file at: {path}")

    # Resize the mask to the target size using nearest-neighbor interpolation
    mask = cv2.resize(mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

    mask = (mask > 127).astype(np.float32)
    mask = mask.reshape((1, *mask.shape))  # 1, H, W
    return mask


class Knee_dataset(Dataset):
    def __init__(self, df, base_dir='data'):
        self.df = df
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        # Use correct column names from CSV
        image_path = os.path.join(self.base_dir, row['xrays'])
        mask_path_raw = row['masks']
        
        # Handle both forward and backward slashes in paths
        image_path = image_path.replace('/', os.sep).replace('\\', os.sep)

        image = read_xray(image_path)

        # Handle test data without masks
        if pd.isna(mask_path_raw) or mask_path_raw == 'None':
            has_mask = False
            mask = np.zeros_like(image, dtype=np.float32)
        else:
            has_mask = True
            mask_path = os.path.join(self.base_dir, mask_path_raw)
            mask_path = mask_path.replace('/', os.sep).replace('\\', os.sep)
            mask = read_mask(mask_path)

        res = {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "has_mask": has_mask
        }

        return res