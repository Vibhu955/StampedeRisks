
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from app.models.csrnet import CSRNet
from app.datasets.shanghaitech import ShanghaiTechDataset
from app.datasets.ucf_qnrf import UCFQNRFDataset
from app.config import CSRNET_WEIGHTS


def get_dataset(name: str, root: Path):
	name = name.lower()
	if name in {"shanghai", "shanghaitech", "sha"}:
		return ShanghaiTechDataset(root=root, split="train")
	elif name in {"ucf", "ucf-qnrf", "qnrf"}:
		return UCFQNRFDataset(root=root, split="train")
	else:
		raise ValueError(f"Unknown dataset: {name}")


def train(dataset: str, data_root: Path, epochs: int = 50, batch_size: int = 2, lr: float = 1e-5, out: Path = CSRNET_WEIGHTS):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Training on device: {device}")

	model = CSRNet().to(device)
	opt = optim.Adam(model.parameters(), lr=lr)
	crit = nn.MSELoss()

	ds = get_dataset(dataset, data_root)
	dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

	model.train()
	for e in range(epochs):
		print(f"\n🌀 Starting epoch {e+1}/{epochs}...")
		loss_sum = 0.0
		for i, (img, density) in enumerate(dl):
			img, density = img.to(device), density.to(device)

			pred = model(img)
			# Resize density to pred size if needed
			if pred.shape[-2:] != density.shape[-2:]:
				density = nn.functional.interpolate(density, size=pred.shape[-2:], mode="bilinear", align_corners=False)

			loss = crit(pred, density)
			opt.zero_grad()
			loss.backward()
			opt.step()

			loss_sum += float(loss.item())
			if i % 10 == 0:
				print(f"  Batch {i}/{len(dl)} | Loss: {loss.item():.4f}")

		avg_loss = loss_sum / len(dl)
		print(f"✅ Epoch {e+1} complete | Average Loss: {avg_loss:.4f}")

	out.parent.mkdir(parents=True, exist_ok=True)
	torch.save(model.state_dict(), str(out))
	print(f"\n💾 Saved trained weights to: {out}")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", type=str, required=True, help="shanghaitech or ucf-qnrf")
	parser.add_argument("--data_root", type=str, required=True)
	parser.add_argument("--epochs", type=int, default=50)
	parser.add_argument("--batch_size", type=int, default=2)
	parser.add_argument("--lr", type=float, default=1e-5)
	args = parser.parse_args()

	train(
		dataset=args.dataset,
		data_root=Path(args.data_root),
		epochs=args.epochs,
		batch_size=args.batch_size,
		lr=args.lr,
	)


if __name__ == "__main__":
	main()
