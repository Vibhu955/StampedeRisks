from pathlib import Path
from typing import Tuple, List
import numpy as np
import torch
from torch.utils.data import Dataset
import scipy.io as sio
import cv2

from app.datasets.density_prep import make_density_map


class UCFQNRFDataset(Dataset):
	def __init__(self, root: Path, split: str = "train", sigma: float = 4.0):
		self.root = Path(root)
		self.split = split
		self.sigma = sigma
		self.img_paths = sorted(list((self.root / split / "images").glob("*.jpg")))

	def __len__(self):
		return len(self.img_paths)

	def _load_points(self, img_path: Path) -> List[Tuple[int, int]]:
		mat_path = img_path.with_suffix(".mat").as_posix().replace("images/", "ground_truth/")
		mat = sio.loadmat(mat_path)
		pts = mat.get("annPoints")
		points = [(int(x), int(y)) for x, y in pts] if pts is not None else []
		return points

	def __getitem__(self, idx):
		img_path = self.img_paths[idx]
		img = cv2.imread(str(img_path))
		img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		points = self._load_points(img_path)
		density = make_density_map(img, points, sigma=self.sigma)
		img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
		density_t = torch.from_numpy(density).unsqueeze(0).float()
		return img_t, density_t


