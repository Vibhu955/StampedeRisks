

from pathlib import Path
from typing import Tuple, List
import numpy as np
import torch
from torch.utils.data import Dataset
import scipy.io as sio
import cv2

from app.datasets.density_prep import make_density_map


class ShanghaiTechDataset(Dataset):
    def __init__(self, root: Path, split: str = "train", sigma: float = 4.0, target_size: Tuple[int, int] = (512, 512)):
        self.root = Path(root)
        self.split = split
        self.sigma = sigma
        self.target_size = target_size

        self.img_paths = sorted(list((self.root / f"{split}_data" / "images").glob("*.jpg")))
        print(f"Found {len(self.img_paths)} images in {self.root / f'{split}_data' / 'images'}")

    def __len__(self):
        return len(self.img_paths)

    def _load_points(self, img_path: Path) -> List[Tuple[int, int]]:
        # Map image path to corresponding ground truth .mat
        mat_path = img_path.with_suffix(".mat").as_posix().replace("images/IMG_", "ground_truth/GT_IMG_")
        mat = sio.loadmat(mat_path)

        # Robust extraction of (x, y) points across dataset variants
        info = mat.get("image_info")
        if info is None:
            # Fallback common key
            info = mat.get("annPoints")
            if info is None:
                return []
            pts = info
        else:
            # Standard ShanghaiTech structure
            try:
                pts = info[0][0][0][0][0]
            except Exception:
                pts = info[0][0][0][0][0][0]

        # Ensure (x, y) ordering; prior code incorrectly swapped axes
        points = [(int(float(x)), int(float(y))) for x, y in pts]
        return points

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]

        # Load image
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        # Load points
        points = self._load_points(img_path)

        # Compute resize ratios
        target_w, target_h = self.target_size
        w_ratio = target_w / w
        h_ratio = target_h / h

        # Resize image
        img = cv2.resize(img, (target_w, target_h))

        # Adjust annotation points for resized image
        points = [(int(x * w_ratio), int(y * h_ratio)) for (x, y) in points]

        # Create density map
        density = make_density_map(img, points, sigma=self.sigma)

        # Convert to tensors
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        density_t = torch.from_numpy(density).unsqueeze(0).float()

        return img_t, density_t
