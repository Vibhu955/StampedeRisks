from pathlib import Path
from typing import Optional, List
import numpy as np
import cv2
import matplotlib.pyplot as plt


def overlay_heatmap_on_image(image_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.6, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
	img = image_bgr.copy()
	hm = heatmap.astype(np.float32)
	if hm.max() > 0:
		hm = hm / (hm.max() + 1e-6)
	hm_color = cv2.applyColorMap((hm * 255).astype(np.uint8), colormap)
	blended = cv2.addWeighted(img, 1 - alpha, hm_color, alpha, 0)
	return blended


def save_risk_curve(risks: List[float], out_path: Path, title: str = "Risk over Time") -> None:
	out_path.parent.mkdir(parents=True, exist_ok=True)
	plt.figure(figsize=(8, 3))
	plt.plot(risks, label="risk", color="red")
	plt.ylim(0, 1)
	plt.xlabel("Frame")
	plt.ylabel("Risk")
	plt.title(title)
	plt.grid(True, alpha=0.3)
	plt.legend()
	plt.tight_layout()
	plt.savefig(str(out_path), dpi=200)
	plt.close()
