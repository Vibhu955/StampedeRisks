## Stampede Risk Detection Backend (Python)

- FastAPI backend integrating:
  - YOLOv8 for anomaly/person detection
  - CSRNet for crowd density estimation
  - Temporal LSTM for risk trend modeling
- Dataset download via kagglehub for ShanghaiTech, UCF-QNRF, UCF-Crime, CUHK.

### Setup

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

### Download Datasets

```bash
python -m app.datasets.download --all
```

### Train Density Model

```bash
python -m app.training.train_density --dataset shanghaitech --epochs 100
```

### Train Temporal Model

```bash
python -m app.training.train_temporal --epochs 50
```

### Run Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### API
- POST `/inference/frame` - multipart image, returns density, anomalies, and risk score.


