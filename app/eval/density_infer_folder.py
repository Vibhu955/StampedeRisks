import argparse
from pathlib import Path
import csv
import cv2
import numpy as np
import torch

from app.services.density import DensityService
from app.config import CSRNET_WEIGHTS
from app.utils.visualization import overlay_heatmap_on_image


def run(images_dir: Path, out_dir: Path, weights: Path = CSRNET_WEIGHTS):
	out_dir.mkdir(parents=True, exist_ok=True)
	(out_dir / "heatmaps").mkdir(parents=True, exist_ok=True)

	density = DensityService(weights_path=str(weights))
	csv_file = open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8")
	writer = csv.writer(csv_file)
	writer.writerow(["file", "pred_count"]) 

	imgs = list(images_dir.rglob("*.jpg")) + list(images_dir.rglob("*.png"))
	for p in imgs:
		img = cv2.imread(str(p))
		if img is None:
			continue
		hm, cnt = density.infer(img)
		vis = overlay_heatmap_on_image(img, hm)
		cv2.imwrite(str(out_dir / "heatmaps" / p.name), vis)
		writer.writerow([str(p), float(cnt)])

	csv_file.close()
	print(f"Saved overlays and counts to {out_dir}")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--images_dir", required=True)
	ap.add_argument("--out_dir", required=True)
	ap.add_argument("--weights", default=str(CSRNET_WEIGHTS))
	args = ap.parse_args()
	run(Path(args.images_dir), Path(args.out_dir), Path(args.weights))


if __name__ == "__main__":
	main()
