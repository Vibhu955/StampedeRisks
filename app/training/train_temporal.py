import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

from app.services.temporal import TemporalLSTM, TemporalTransformer
from app.config import TEMPORAL_WEIGHTS


class ToyTemporalDataset(Dataset):
	def __init__(self, length: int = 1000, window: int = 30):
		self.window = window
		self.features = []
		self.targets = []
		for _ in range(length):
			people = np.random.poisson(30)
			density = np.random.poisson(30)
			anomaly = float(np.random.rand() < 0.1)
			risk = np.clip(0.01 * people + 0.01 * density + 0.4 * anomaly + np.random.randn() * 0.02, 0, 1)
			seq = np.stack([
				people + np.random.randn(window) * 2.0,
				density + np.random.randn(window) * 2.0,
				anomaly + (np.random.rand(window) < 0.05).astype(float),
			], axis=1)
			self.features.append(seq.astype(np.float32))
			self.targets.append(risk.astype(np.float32))

	def __len__(self):
		return len(self.features)

	def __getitem__(self, idx):
		return torch.from_numpy(self.features[idx]), torch.tensor(self.targets[idx]).unsqueeze(0)


def train(model_type: str = "lstm", epochs: int = 5, batch_size: int = 32, lr: float = 1e-3, out: Path = TEMPORAL_WEIGHTS):
	model = TemporalLSTM() if model_type == "lstm" else TemporalTransformer()
	opt = optim.Adam(model.parameters(), lr=lr)
	crit = nn.BCELoss()
	ds = ToyTemporalDataset()
	dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
	model.train()
	for e in range(epochs):
		loss_sum = 0.0
		for x, y in dl:
			pred = model(x)
			loss = crit(pred, y)
			opt.zero_grad()
			loss.backward()
			opt.step()
			loss_sum += float(loss.item())
		print(f"epoch {e+1}: loss={loss_sum/len(dl):.4f}")
	out.parent.mkdir(parents=True, exist_ok=True)
	torch.save(model.state_dict(), str(out))
	print(f"Saved weights to {out}")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--model_type", type=str, default="lstm", choices=["lstm", "transformer"])
	parser.add_argument("--epochs", type=int, default=5)
	args = parser.parse_args()
	train(model_type=args.model_type, epochs=args.epochs)


if __name__ == "__main__":
	main()
