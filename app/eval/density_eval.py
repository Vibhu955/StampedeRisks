
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from skimage.metrics import structural_similarity as ssim
import csv
import cv2
from tqdm import tqdm  # progress bar

from app.models.csrnet import CSRNet
from app.datasets.shanghaitech import ShanghaiTechDataset
from app.datasets.ucf_qnrf import UCFQNRFDataset
from app.utils.visualization import overlay_heatmap_on_image


# --------------------------
# Dataset loader helper
# --------------------------
def get_dataset(name: str, root: Path, split: str):
    name = name.lower()
    if name in {"shanghai", "shanghaitech", "sha"}:
        return ShanghaiTechDataset(root=root, split=split)
    elif name in {"ucf", "ucf-qnrf", "qnrf"}:
        return UCFQNRFDataset(root=root, split=split)
    else:
        raise ValueError(f"Unknown dataset: {name}")


# --------------------------
# Evaluation function
# --------------------------
@torch.inference_mode()
def evaluate(
    dataset: str,
    data_root: Path,
    weights: Path,
    split: str = "test",
    batch_size: int = 1,
    save_dir: Path | None = None,
    max_samples: int | None = None,  # optional to limit evaluation size
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📦 Evaluating CSRNet on device: {device}")

    # Initialize model and load weights
    model = CSRNet().to(device).eval()
    if weights.exists():
        model.load_state_dict(torch.load(str(weights), map_location=device), strict=False)
        print(f"✅ Loaded weights from {weights}")
    else:
        print(f"⚠️ Warning: weights not found at {weights}, using untrained model.")

    # Load dataset and dataloader
    ds = get_dataset(dataset, data_root, split)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    print(f"📸 Found {len(ds)} samples in split '{split}'")

    # Prepare saving dirs
    csv_writer = None
    csv_file = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "heatmaps").mkdir(parents=True, exist_ok=True)
        csv_path = save_dir / "metrics.csv"
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["index", "pred_count", "gt_count", "abs_err", "sq_err", "ssim"])

    # Metrics accumulation
    mae_list, mse_list, ssim_list = [], [], []

    for idx, (img_t, gt) in enumerate(tqdm(dl, desc="🔍 Evaluating")):
        if max_samples is not None and idx >= max_samples:
            break

        img_t, gt = img_t.to(device), gt.to(device)

        pred = model(img_t)
        if pred.shape[-2:] != gt.shape[-2:]:
            gt = F.interpolate(gt, size=pred.shape[-2:], mode="bilinear", align_corners=False)

        pred_np = pred[:, 0].detach().cpu().numpy()
        gt_np = gt[:, 0].detach().cpu().numpy()

        # Loop through batch items
        for b, (p, g) in enumerate(zip(pred_np, gt_np)):
            pc, gc = float(p.sum()), float(g.sum())
            abs_err = abs(pc - gc)
            sq_err = (pc - gc) ** 2
            mae_list.append(abs_err)
            mse_list.append(sq_err)

            # compute SSIM safely
            ssim_val = ssim(
                (p / (p.max() + 1e-6)).astype(np.float32),
                (g / (g.max() + 1e-6)).astype(np.float32),
                data_range=1.0
            )
            ssim_list.append(ssim_val)

            # Save overlay if requested
            if save_dir is not None:
                img_rgb = (img_t[b].permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8)
                hm = p
                overlay = overlay_heatmap_on_image(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), hm)
                cv2.imwrite(str(save_dir / "heatmaps" / f"{idx:05d}_{b}.jpg"), overlay)
                csv_writer.writerow([idx, pc, gc, abs_err, sq_err, ssim_val])

    # Close CSV
    if csv_file is not None:
        csv_file.close()

    # Compute average metrics
    mae = float(np.mean(mae_list)) if mae_list else 0.0
    mse_val = float(np.mean(mse_list)) if mse_list else 0.0
    ssim_val = float(np.mean(ssim_list)) if ssim_list else 0.0

    print(f"\n✅ Evaluation complete")
    print(f"📊 MAE={mae:.4f}, MSE={mse_val:.4f}, SSIM={ssim_val:.4f}")

    return mae, mse_val, ssim_val


# --------------------------
# CLI usage
# --------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate CSRNet model on crowd counting datasets.")
    parser.add_argument("--dataset", required=True, help="Dataset name: shanghaitech or ucf-qnrf")
    parser.add_argument("--data_root", required=True, help="Path to dataset root")
    parser.add_argument("--weights", required=True, help="Path to trained CSRNet weights")
    parser.add_argument("--split", default="test", help="Dataset split (train/test)")
    parser.add_argument("--save_dir", default=None, help="Optional output directory for heatmaps & CSV")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional limit on number of test samples")
    args = parser.parse_args()

    save_dir = Path(args.save_dir) if args.save_dir else None

    evaluate(
        dataset=args.dataset,
        data_root=Path(args.data_root),
        weights=Path(args.weights),
        split=args.split,
        save_dir=save_dir,
        max_samples=args.max_samples
    )


if __name__ == "__main__":
    main()
