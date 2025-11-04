from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import cv2
from pathlib import Path

from app.models.csrnet import CSRNet

class DensityService:
	def __init__(self, weights_path: str):
		self.device = torch.device("cpu")
		self.model = CSRNet().to(self.device)
		w = Path(weights_path)
		if w.exists():
			state = torch.load(str(w), map_location=self.device)
			self.model.load_state_dict(state, strict=False)
		self.model.eval()

	@torch.inference_mode()
	def infer(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
		h, w = frame_bgr.shape[:2]
		img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
		img = cv2.resize(img, (512, 512))
		t = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
		t = t.to(self.device)
		m = self.model(t)[0, 0].cpu().numpy()
		m = cv2.resize(m, (w, h))
		count = float(m.sum())
		return m, max(count, 0.0)
