import argparse
from pathlib import Path
import cv2
import csv

from app.pipeline.risk_fusion import RiskFusionPipeline
from app.config import CSRNET_WEIGHTS, TEMPORAL_WEIGHTS, YOLO_MODEL_NAME
from app.utils.visualization import save_risk_curve


def run(video_path: Path, out_dir: Path, write_video: bool = False) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)
	cap = cv2.VideoCapture(str(video_path))
	if not cap.isOpened():
		raise RuntimeError(f"Cannot open video: {video_path}")

	pipeline = RiskFusionPipeline(
		csrnet_weights_path=str(CSRNET_WEIGHTS),
		temporal_weights_path=str(TEMPORAL_WEIGHTS),
		yolo_model_name=YOLO_MODEL_NAME,
	)

	fps = cap.get(cv2.CAP_PROP_FPS) or 25
	w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
	h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

	writer = None
	if write_video:
		writer = cv2.VideoWriter(str(out_dir / "risk_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

	risks = []
	csv_file = open(out_dir / "risk_scores.csv", "w", newline="", encoding="utf-8")
	csv_writer = csv.writer(csv_file)
	csv_writer.writerow(["frame", "people_count", "density_count", "risk_score"]) 

	idx = 0
	while True:
		ret, frame = cap.read()
		if not ret:
			break
		res = pipeline.process_frame(frame)
		risks.append(float(res["risk_score"]))
		csv_writer.writerow([idx, res["people_count"], res["density_count"], res["risk_score"]])
		if writer is not None:
			vis = frame.copy()
			color = (0,255,0) if res["risk_score"] < 0.3 else (0,255,255) if res["risk_score"] < 0.7 else (0,0,255)
			cv2.putText(vis, f"risk: {res['risk_score']:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
			cv2.putText(vis, f"people: {res['people_count']} density: {res['density_count']:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
			writer.write(vis)
		idx += 1

	cap.release()
	if writer is not None:
		writer.release()
	csv_file.close()
	save_risk_curve(risks, out_dir / "risk_curve.png")
	print(f"Saved outputs to {out_dir}")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--video", required=True)
	ap.add_argument("--out_dir", required=True)
	ap.add_argument("--write_video", action="store_true")
	args = ap.parse_args()
	run(Path(args.video), Path(args.out_dir), write_video=args.write_video)


if __name__ == "__main__":
	main()
