from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "weights"

# Create dirs on import
DATA_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Model default paths
CSRNET_WEIGHTS = WEIGHTS_DIR / "csrnet.pth"
TEMPORAL_WEIGHTS = WEIGHTS_DIR / "temporal_lstm.pth"
YOLO_MODEL_NAME = "yolov8n.pt"


