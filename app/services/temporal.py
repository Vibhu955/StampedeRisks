from typing import List, Dict, Any, Literal
import torch
import torch.nn as nn
from collections import deque


class TemporalLSTM(nn.Module):
	def __init__(self, input_size: int = 3, hidden_size: int = 32, num_layers: int = 1):
		super().__init__()
		self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
		self.head = nn.Sequential(
			nn.Linear(hidden_size, 1), nn.Sigmoid()
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		out, _ = self.lstm(x)
		y = self.head(out[:, -1, :])
		return y


class TemporalTransformer(nn.Module):
	def __init__(self, input_size: int = 3, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
		super().__init__()
		self.proj = nn.Linear(input_size, d_model)
		encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
		self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
		self.head = nn.Sequential(
			nn.Linear(d_model, 1), nn.Sigmoid()
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.proj(x)
		h = self.encoder(x)
		y = self.head(h[:, -1, :])
		return y


class TemporalService:
	def __init__(self, weights_path: str, window: int = 30, model_type: Literal["lstm", "transformer"] = "lstm"):
		self.model = TemporalLSTM() if model_type == "lstm" else TemporalTransformer()
		self.device = torch.device("cpu")
		self.model.to(self.device)
		# Optional: load weights if available
		try:
			state = torch.load(weights_path, map_location=self.device)
			self.model.load_state_dict(state, strict=False)
		except Exception:
			pass
		self.model.eval()
		self.window = window
		self.buffer: deque = deque(maxlen=window)

	@torch.inference_mode()
	def update_and_score(self, people_count: int, density_count: float, anomaly_events: List[Dict[str, Any]]) -> float:
		anomaly_score = 1.0 if len(anomaly_events) > 0 else 0.0
		self.buffer.append([float(people_count), float(density_count), anomaly_score])
		seq = torch.tensor([list(self.buffer)], dtype=torch.float32, device=self.device)
		if seq.shape[1] < 2:
			# bootstrap low-history with heuristic weighting
			base = 0.02 * people_count + 0.005 * density_count + 0.5 * anomaly_score
			return float(max(0.0, min(1.0, base)))
		y = self.model(seq).item()
		return float(y)
