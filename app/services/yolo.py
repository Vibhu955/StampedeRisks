from typing import Tuple, Dict, Any, List, Optional, Set
import numpy as np

try:
	from ultralytics import YOLO
except Exception:  # pragma: no cover
	YOLO = None  # type: ignore
try:  # optional torch for device selection
	import torch  # type: ignore
except Exception:  # pragma: no cover
	torch = None  # type: ignore


class YoloService:
	def __init__(self, model_name: str = "yolov8n.pt", classes_of_interest: Optional[Set[str]] = None) -> None:
		self.model_name = model_name
		self.model = YOLO(model_name) if YOLO is not None else None
		self.device = (0 if (torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available()) else "cpu")
		self.classes_of_interest = classes_of_interest

	def infer(self, frame_bgr: np.ndarray) -> Tuple[int, List[Dict[str, Any]]]:
		if self.model is None:
			return 0, []
		# Optimized for maximum accuracy: higher confidence threshold for precision
		# Use 640px for optimal speed/accuracy balance
		results = self.model.predict(
			source=frame_bgr,
			imgsz=640,
			verbose=False,
			conf=0.25,  # Balanced threshold for precision
			iou=0.45,  # NMS IoU threshold for better non-max suppression
			classes=[0],  # person class in COCO
			device=self.device,
			half=False,  # Use full precision for maximum accuracy
		)
		people = 0
		anomalies: List[Dict[str, Any]] = []
		for r in results:
			for b in r.boxes:
				cls_id = int(b.cls.item()) if hasattr(b.cls, 'item') else int(b.cls)
				name = r.names.get(cls_id, str(cls_id))
				if name == "person":
					people += 1
				if self.classes_of_interest is not None and name in self.classes_of_interest:
					anomalies.append({"type": name, "conf": float(b.conf.item())})
				elif name in {"fall", "run", "crowd"}:
					anomalies.append({"type": name, "conf": float(b.conf.item())})
		return people, anomalies
