from typing import Dict, Any
import numpy as np
import cv2

from app.services.yolo import YoloService
from app.services.density import DensityService
from app.services.temporal import TemporalService


class RiskFusionPipeline:
	def __init__(self, csrnet_weights_path: str, temporal_weights_path: str, yolo_model_name: str):
		self.yolo = YoloService(model_name=yolo_model_name)
		self.density = DensityService(weights_path=csrnet_weights_path)
		self.temporal = TemporalService(weights_path=temporal_weights_path)
		self.prev_gray = None

	def _flow_anomalies(self, frame_bgr: np.ndarray) -> float:
		gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
		if self.prev_gray is None or self.prev_gray.shape != gray.shape:
			# Bootstrap motion from spatial texture when no previous frame
			# Use Laplacian variance as a simple proxy for activity
			lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
			self.prev_gray = gray
			return float(np.clip(lap_var / 1000.0, 0.0, 1.0))
		flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
		self.prev_gray = gray
		mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
		return float(np.clip(np.mean(mag) / 5.0, 0.0, 1.0))

	def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
		people_count, anomalies = self.yolo.infer(frame_bgr)
		density_map, density_count = self.density.infer(frame_bgr)
		# Fallback if density map very low but YOLO found people
		# Scale people count to approximate density (rough estimate: 1 person = ~10-50 density units)
		if density_count < 1.0 and people_count > 0:
			# Use people count scaled as fallback density estimate
			density_count = float(people_count * 25.0)  # Rough scaling factor
		motion_score = self._flow_anomalies(frame_bgr)
		if motion_score > 0.6:
			anomalies = anomalies or []
			anomalies.append({"type": "high_motion", "score": motion_score})
		# Crowd-level anomaly based on density/people thresholds
		if density_count > 500.0 or people_count >= 50:
			anomalies = anomalies or []
			anomalies.append({"type": "crowded_area", "score": float(min(1.0, density_count / 2000.0))})
		risk_score = self.temporal.update_and_score(
			people_count=people_count,
			density_count=density_count,
			anomaly_events=anomalies,
		)
		return {
			"people_count": people_count,
			"density_count": density_count,
			"anomalies": anomalies,
			"risk_score": risk_score,
		}
