import os
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

from .metrics import IGNORE_INDEX

class XBDDataset(Dataset):
    """
    Dataset loader for xBD paired pre- and post-disaster satellite imagery.
    Loads:
      - Pre-disaster optical RGB (3 channels)
      - Post-disaster optical RGB (3 channels)
      - Target damage mask (1 channel, values 0-4: background, no damage, minor, major, destroyed)
    """
    def __init__(self, data_dir, img_size=512, is_train=True, max_samples=None):
        self.data_dir = str(data_dir)
        self.img_size = img_size
        self.is_train = is_train

        images_dir = os.path.join(self.data_dir, "images")
        targets_dir = os.path.join(self.data_dir, "targets")

        if not os.path.exists(images_dir) or not os.path.exists(targets_dir):
            raise FileNotFoundError(
                f"Dataset path '{data_dir}' is invalid. It must contain 'images/' and 'targets/' directories.\n"
                f"Checked:\n  - {images_dir}\n  - {targets_dir}\n"
                "Please configure XBD_TRAIN_DIR and XBD_VAL_DIR in your .env file or pass --train-dir/--val-dir."
            )

        # Match post-disaster targets with pre- and post-disaster images
        target_files = sorted([f for f in os.listdir(targets_dir) if f.endswith("_post_disaster_target.png")])
        if len(target_files) == 0:
            raise ValueError(f"No '_post_disaster_target.png' files found in '{targets_dir}'.")

        self.samples = []
        for target_file in target_files:
            prefix = target_file.replace("_post_disaster_target.png", "")
            pre_name = f"{prefix}_pre_disaster.png"
            post_name = f"{prefix}_post_disaster.png"

            pre_path = os.path.join(images_dir, pre_name)
            post_path = os.path.join(images_dir, post_name)
            target_path = os.path.join(targets_dir, target_file)

            if os.path.exists(pre_path) and os.path.exists(post_path):
                self.samples.append({
                    "pre_path": pre_path,
                    "post_path": post_path,
                    "target_path": target_path,
                    "id": prefix,
                    "event": prefix.rsplit("_", 1)[0]
                })

        if len(self.samples) == 0:
            raise ValueError(f"No matching (pre, post, target) triplets found in '{data_dir}'.")

        # Even subsampling across disaster events if max_samples is specified
        if max_samples is not None and max_samples < len(self.samples):
            indices = np.linspace(0, len(self.samples) - 1, max_samples).round().astype(int)
            self.samples = [self.samples[i] for i in indices]

        # Normalization with standard ImageNet statistics
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

        if self.is_train:
            self.transform = A.Compose([
                A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0),
                A.RandomCrop(height=img_size, width=img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ], additional_targets={'image_post': 'image'})
        else:
            # Full native resolution evaluation (no spatial resizing)
            self.transform = A.Compose([
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ], additional_targets={'image_post': 'image'})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load RGB images and 8-bit target mask
        pre_img = np.array(Image.open(sample["pre_path"]).convert("RGB"))
        post_img = np.array(Image.open(sample["post_path"]).convert("RGB"))
        target_mask = np.array(Image.open(sample["target_path"]))
        if target_mask.ndim == 3:  # tolerate masks accidentally saved as RGB/RGBA
            target_mask = target_mask[..., 0]

        # Pixels outside the valid classes 0..4 (e.g. 255 artifacts) become IGNORE_INDEX instead of being
        # clipped to 4, which would silently relabel them as 'destroyed'. Loss and metrics skip them.
        invalid = (target_mask < 0) | (target_mask > 4)
        if invalid.any():
            target_mask = np.where(invalid, IGNORE_INDEX, target_mask).astype(np.uint8)

        # Apply paired transforms
        augmented = self.transform(image=pre_img, image_post=post_img, mask=target_mask)

        return {
            "pre": augmented['image'],                 # [3, H, W]
            "post": augmented['image_post'],           # [3, H, W]
            "target": augmented['mask'].long(),        # [H, W] with classes 0..4
            "id": sample["id"],
            "event": sample["event"]
        }
