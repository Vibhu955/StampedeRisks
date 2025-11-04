from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional
import numpy as np
import cv2
import time
from pathlib import Path
import uuid

from app.config import CSRNET_WEIGHTS, TEMPORAL_WEIGHTS, YOLO_MODEL_NAME
from app.pipeline.risk_fusion import RiskFusionPipeline
from app.eval.density_eval import evaluate as density_evaluate
from app.eval.temporal_eval import evaluate as temporal_evaluate
from app.eval.yolo_metrics import evaluate_yolo
from app.services.yolo import YoloService

app = FastAPI(title="Stampede Risk Detection API")

# Create output directories
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
HEATMAP_DIR = OUTPUT_DIR / "heatmaps"
HEATMAP_DIR.mkdir(exist_ok=True)

pipeline = RiskFusionPipeline(
	csrnet_weights_path=str(CSRNET_WEIGHTS),
	temporal_weights_path=str(TEMPORAL_WEIGHTS),
	yolo_model_name=YOLO_MODEL_NAME,
)


class MetricsRequest(BaseModel):
	dataset: Optional[str] = None
	data_root: Optional[str] = None
	csrnet_weights: Optional[str] = None
	temporal_weights: Optional[str] = None
	temporal_model_type: Optional[str] = "transformer"
	yolo_images_dir: Optional[str] = None
	yolo_model: Optional[str] = None
	yolo_annotations: Optional[str] = None 


class TrainRequest(BaseModel):
	dataset: str
	data_root: str
	epochs: int = 50
	batch_size: int = 2
	lr: float = 1e-5

@app.get("/health")
def health() -> Dict[str, str]:
	return {"status": "ok"}

@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
	"""Return model performance metrics and system status"""
	return {
		"models": {
			"yolo": {
				"model_name": YOLO_MODEL_NAME,
				"status": "loaded" if pipeline.yolo.model is not None else "not_available"
			},
			"csrnet": {
				"weights_path": str(CSRNET_WEIGHTS),
				"weights_loaded": CSRNET_WEIGHTS.exists(),
				"status": "loaded"
			},
			"temporal": {
				"weights_path": str(TEMPORAL_WEIGHTS),
				"weights_loaded": TEMPORAL_WEIGHTS.exists(),
				"status": "loaded"
			}
		},
		"system": {
			"buffer_size": len(pipeline.temporal.buffer),
			"max_buffer_size": pipeline.temporal.window,
			"optical_flow_ready": pipeline.prev_gray is not None
		}
	}

@app.post("/inference/frame")
async def inference_frame(file: UploadFile = File(...)):
	start_time = time.time()
	content = await file.read()
	nparr = np.frombuffer(content, np.uint8)
	frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
	if frame is None:
		return JSONResponse(status_code=400, content={"error": "Invalid image"})

	result = pipeline.process_frame(frame)
	processing_time = time.time() - start_time
	
	# Add evaluation metrics to response
	result["density_count"] = float(round(result["density_count"], 2))
	result["risk_score"] = float(round(result["risk_score"], 2))

	result.update({
		"metrics": {
			"processing_time_ms": round(processing_time * 1000, 2),
			"frame_dimensions": {
				"height": frame.shape[0],
				"width": frame.shape[1],
				"channels": frame.shape[2]
			},
			"model_confidence": {
				"yolo_detections": result["people_count"],
				"density_confidence": "high" if result["density_count"] > 50 else "medium" if result["density_count"] > 10 else "low",
				"temporal_buffer_utilization": float(round(len(pipeline.temporal.buffer) / pipeline.temporal.window, 3)),
				"anomaly_detection_active": len(result["anomalies"]) > 0
			},
			"risk_assessment": {
				"risk_level": "high" if result["risk_score"] > 0.7 else "medium" if result["risk_score"] > 0.3 else "low",
				"risk_trend": "increasing" if len(pipeline.temporal.buffer) > 1 and result["risk_score"] > pipeline.temporal.buffer[-2][2] else "stable"
			}
		}
	})
	
	return result


@app.post("/inference/heatmap")
async def inference_heatmap(file: UploadFile = File(...)):
	content = await file.read()
	nparr = np.frombuffer(content, np.uint8)
	frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
	if frame is None:
		return JSONResponse(status_code=400, content={"error": "Invalid image"})
	# use density service directly
	density_map, density_count = pipeline.density.infer(frame)
	# create overlay
	from app.utils.visualization import overlay_heatmap_on_image
	overlay = overlay_heatmap_on_image(frame, density_map)
	
	# Save to file instead of base64
	heatmap_id = str(uuid.uuid4())
	heatmap_path = HEATMAP_DIR / f"{heatmap_id}.png"
	cv2.imwrite(str(heatmap_path), overlay)
	
	return {
		"density_count": float(round(density_count, 2)),
		"heatmap_file": f"heatmaps/{heatmap_id}.png",
		"heatmap_url": f"/outputs/heatmaps/{heatmap_id}.png"
	}


@app.post("/metrics/generate")
async def generate_metrics(payload: MetricsRequest):
	"""Generate model metrics on demand.
	Returns metrics for YOLO, CSRNet, and LSTM/Transformer models.
	"""
	resp: Dict[str, Any] = {"yolo": {}, "csrnet": {}, "temporal": {}}

	# YOLO metrics (people count summary + optional mAP50/PR/F1 if annotations provided)
	if payload.yolo_images_dir:
		try:
			yolo = YoloService(model_name=payload.yolo_model or YOLO_MODEL_NAME)
			paths = list(Path(payload.yolo_images_dir).rglob('*.jpg')) + list(Path(payload.yolo_images_dir).rglob('*.png'))
			counts = []
			for p in paths[:1000]:  # cap for safety
				img = cv2.imread(str(p))
				if img is None:
					continue
				c, _ = yolo.infer(img)
				counts.append(c)
			if counts:
				resp["yolo"] = {
					"model_name": payload.yolo_model or YOLO_MODEL_NAME,
					"num_images": len(counts),
					"mean_people": float(round(float(np.mean(counts)), 2)),
					"median_people": float(np.median(counts)),
					"max_people": int(np.max(counts)),
					"min_people": int(np.min(counts))
				}
			else:
				resp["yolo"] = {"num_images": 0, "error": "No images processed"}
		except Exception as e:
			resp["yolo"] = {"error": str(e)}

		# If COCO annotations provided, compute metrics
		ann_path = getattr(payload, 'yolo_annotations', None)
		if ann_path:
			try:
				m = evaluate_yolo(Path(payload.yolo_images_dir), Path(ann_path), model_name=payload.yolo_model or YOLO_MODEL_NAME)
				if "error" not in m:
					resp["yolo"].update(m)
			except Exception as e:
				resp["yolo"]["metrics_error"] = str(e)

	# CSRNet metrics (density evaluation)
	if payload.dataset and payload.data_root:
		try:
			w = Path(payload.csrnet_weights) if payload.csrnet_weights else CSRNET_WEIGHTS
			mae, mse_val, ssim_val = density_evaluate(
				payload.dataset, 
				Path(payload.data_root), 
				w, 
				split="test", 
				batch_size=1, 
				save_dir=None
			)
			resp["csrnet"] = {
				"model": "CSRNet",
				"MAE": float(round(mae, 2)),
				"MSE": float(round(mse_val, 2)),
				"SSIM": float(round(ssim_val, 4)),
				"weights_path": str(w),
				"weights_loaded": w.exists()
			}
		except Exception as e:
			resp["csrnet"] = {"error": str(e)}

	# Temporal metrics (LSTM/Transformer)
	try:
		w = Path(payload.temporal_weights) if payload.temporal_weights else TEMPORAL_WEIGHTS
		model_type = payload.temporal_model_type or "transformer"
		metrics_t = temporal_evaluate(model_type, w)
		resp["temporal"] = {
			"model": f"Temporal{model_type.capitalize()}",
			"Accuracy": float(round(metrics_t.get("Accuracy", 0.0), 4)),
			"AUC": float(round(metrics_t.get("AUC", 0.0), 4)) if metrics_t.get("AUC") is not None else None,
			"F1": float(round(metrics_t.get("F1", 0.0), 4)),
			"RMSE": float(round(metrics_t.get("RMSE", 0.0), 4)),
			"weights_path": str(w),
			"weights_loaded": w.exists()
		}
	except Exception as e:
		resp["temporal"] = {"error": str(e)}

	return resp


@app.post("/train/csrnet")
async def train_csrnet(payload: TrainRequest):
	"""Train CSRNet density estimation model"""
	from app.training.train_density import train
	
	try:
		train(
			dataset=payload.dataset,
			data_root=Path(payload.data_root),
			epochs=payload.epochs,
			batch_size=payload.batch_size,
			lr=payload.lr,
			out=CSRNET_WEIGHTS
		)
		
		# Reload pipeline with new weights
		global pipeline
		pipeline = RiskFusionPipeline(
			csrnet_weights_path=str(CSRNET_WEIGHTS),
			temporal_weights_path=str(TEMPORAL_WEIGHTS),
			yolo_model_name=YOLO_MODEL_NAME,
		)
		
		return {
			"status": "success",
			"weights_saved": str(CSRNET_WEIGHTS),
			"weights_exists": CSRNET_WEIGHTS.exists(),
			"message": f"CSRNet trained for {payload.epochs} epochs"
		}
	except Exception as e:
		return JSONResponse(
			status_code=500,
			content={"status": "error", "error": str(e)}
		)


@app.get("/outputs/heatmaps/{filename}")
async def get_heatmap(filename: str):
	"""Serve heatmap image files"""
	file_path = HEATMAP_DIR / filename
	if file_path.exists():
		return FileResponse(file_path)
	return JSONResponse(status_code=404, content={"error": "File not found"})


