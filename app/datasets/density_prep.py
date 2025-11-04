from pathlib import Path
from typing import Tuple, List
import numpy as np
import cv2


def load_image_paths(root: Path) -> List[Path]:
	return [p for p in root.rglob("*.jpg")]


def make_density_map(img: np.ndarray, points: List[Tuple[int, int]], sigma: float = 4.0) -> np.ndarray:
	h, w = img.shape[:2]
	m = np.zeros((h, w), dtype=np.float32)
	for x, y in points:
		if 0 <= y < h and 0 <= x < w:
			m[y, x] += 1.0
	m = cv2.GaussianBlur(m, (0, 0), sigma)
	return m


