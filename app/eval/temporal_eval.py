import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from app.services.temporal import TemporalLSTM, TemporalTransformer


@torch.inference_mode()
def evaluate(model_type: str, weights: Path, num_samples: int = 200, window: int = 30):
    model = TemporalLSTM() if model_type == "lstm" else TemporalTransformer()
    if weights.exists():
        model.load_state_dict(torch.load(str(weights), map_location="cpu"), strict=False)
    model.eval()

    y_true = []
    y_pred = []
    for _ in range(num_samples):
        people = np.random.poisson(30)
        density = np.random.poisson(30)
        anomaly = float(np.random.rand() < 0.1)
        risk = np.clip(0.01 * people + 0.01 * density + 0.4 * anomaly + np.random.randn() * 0.02, 0, 1)
        seq = np.stack([
            people + np.random.randn(window) * 2.0,
            density + np.random.randn(window) * 2.0,
            anomaly + (np.random.rand(window) < 0.05).astype(float),
        ], axis=1).astype(np.float32)
        x = torch.from_numpy(seq).unsqueeze(0)
        y = float(model(x).item())
        y_pred.append(y)
        y_true.append(1.0 if risk >= 0.5 else 0.0)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_pred_bin = (y_pred_arr >= 0.5).astype(int)
    mse = float(np.mean((y_pred_arr - y_true_arr) ** 2))
    rmse = float(np.sqrt(mse))
    acc = float(accuracy_score(y_true_arr, y_pred_bin))
    f1 = float(f1_score(y_true_arr, y_pred_bin))
    try:
        auc = float(roc_auc_score(y_true_arr, y_pred_arr))
    except Exception:
        auc = float('nan')
    result = {"Accuracy": acc, "AUC": auc, "F1": f1, "RMSE": rmse}
    print(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", default="lstm", choices=["lstm", "transformer"])
    parser.add_argument("--weights", default=str((Path(__file__).resolve().parents[1] / ".." / "weights" / "temporal_lstm.pth").resolve()))
    args = parser.parse_args()
    evaluate(args.model_type, Path(args.weights))


if __name__ == "__main__":
    main()


