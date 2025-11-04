import argparse
from pathlib import Path
import kagglehub

from app.config import DATA_DIR


def download_shanghaitech() -> Path:
	p = kagglehub.dataset_download("tthien/shanghaitech")
	return Path(p)


def download_ucf_qnrf() -> Path:
	p = kagglehub.dataset_download("anhhhhtx/ucf-qnrf")
	return Path(p)


def download_ucf_crime() -> Path:
	p = kagglehub.dataset_download("odins0n/ucf-crime-dataset")
	return Path(p)


def download_cuhk() -> Path:
	p = kagglehub.dataset_download("arbazkhan971/cuhk-face-sketch-database-cufs")
	return Path(p)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--all", action="store_true")
	parser.add_argument("--shanghaitech", action="store_true")
	parser.add_argument("--ucf_qnrf", action="store_true")
	parser.add_argument("--ucf_crime", action="store_true")
	parser.add_argument("--cuhk", action="store_true")
	args = parser.parse_args()

	DATA_DIR.mkdir(parents=True, exist_ok=True)

	if args.all or args.shanghaitech:
		print("Downloading ShanghaiTech...")
		path = download_shanghaitech()
		print(f"Saved at: {path}")
	if args.all or args.ucf_qnrf:
		print("Downloading UCF-QNRF...")
		path = download_ucf_qnrf()
		print(f"Saved at: {path}")
	if args.all or args.ucf_crime:
		print("Downloading UCF-Crime...")
		path = download_ucf_crime()
		print(f"Saved at: {path}")
	if args.all or args.cuhk:
		print("Downloading CUHK...")
		path = download_cuhk()
		print(f"Saved at: {path}")


if __name__ == "__main__":
	main()


