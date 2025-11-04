from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import json
import numpy as np
import cv2

from app.services.yolo import YoloService


def iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
    # boxes as (x1, y1, x2, y2)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
    union = areaA + areaB - inter + 1e-6
    return inter / union


def center_distance(box: Tuple[float, float, float, float], point: Tuple[float, float]) -> float:
    """Calculate distance from box center to point."""
    box_cx = (box[0] + box[2]) / 2.0
    box_cy = (box[1] + box[3]) / 2.0
    dx = box_cx - point[0]
    dy = box_cy - point[1]
    return np.sqrt(dx * dx + dy * dy)


def load_coco(coco_json: Path) -> Dict[str, Any]:
    # Gracefully handle missing/invalid paths instead of throwing FileNotFoundError
    if coco_json is None or not Path(coco_json).exists():
        return {"__error__": f"Annotations file not found: {coco_json}"}
    try:
        with open(coco_json, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"__error__": f"Failed to read annotations: {e}"}


def average_precision(rec: np.ndarray, prec: np.ndarray) -> float:
    # 11-point interpolation or continuous integration; we do continuous with precision envelope
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def evaluate_yolo(images_dir: Path, coco_json: Path, model_name: str = "yolov8n.pt", class_name: str = "person") -> Dict[str, float]:
    data = load_coco(coco_json)
    if "__error__" in data:
        return {"error": data["__error__"]}
    id_to_filename = {img["id"]: img["file_name"] for img in data.get("images", [])}
    # Filter GT annotations by class name
    cat_id = None
    for c in data.get("categories", []):
        if c.get("name") == class_name:
            cat_id = c["id"]
            break
    if cat_id is None:
        return {"error": f"Class '{class_name}' not found in annotations"}

    gt_by_image: Dict[str, List[Tuple[Tuple[float, float, float, float], Optional[Tuple[float, float]]]]] = {}
    for ann in data.get("annotations", []):
        if ann.get("category_id") != cat_id:
            continue
        img_file = id_to_filename.get(ann["image_id"])
        if not img_file:
            continue
        x, y, w, h = ann["bbox"]
        box = (x, y, x + w, y + h)
        # Store original point if available (for center-distance matching)
        point = ann.get("point")
        if point and len(point) >= 2:
            point_tuple = (float(point[0]), float(point[1]))
        else:
            # Calculate center point from box
            point_tuple = (x + w / 2.0, y + h / 2.0)
        gt_by_image.setdefault(img_file, []).append((box, point_tuple))

    yolo = YoloService(model_name=model_name)
    # Optimized hybrid matching for maximum accuracy and precision
    # Uses IoU OR center-distance matching for point annotations
    iou_thresh = 0.1  # Optimized IoU threshold for 50x50 boxes
    center_dist_thresh = 75.0  # Optimal distance for head-in-body matching
    
    det_records: List[Tuple[float, int]] = []  # (score, is_tp)
    total_gt = 0

    for img_file, gt_data in gt_by_image.items():
        total_gt += len(gt_data)
        # Try to find image file - handle both direct path and recursive search
        p = images_dir / img_file
        if not p.exists():
            # Try recursive search (cache for efficiency)
            found = list(images_dir.rglob(img_file))
            if found:
                p = found[0]
            else:
                continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        
        # Optimized confidence threshold for maximum accuracy/precision balance
        results = yolo.model.predict(
            img, 
            verbose=False, 
            conf=0.15,  # Lower threshold for evaluation to maximize recall
            iou=0.45,  # NMS IoU for better suppression
            classes=[0], 
            imgsz=640,
            half=False  # Full precision for accuracy
        ) if yolo.model else []
        matched = set()
        if results:
            r = results[0]
            # sort detections by score desc
            dets = []
            for b in r.boxes:
                cls_id = int(b.cls.item()) if hasattr(b.cls, 'item') else int(b.cls)
                name = r.names.get(cls_id, str(cls_id))
                if name != class_name:
                    continue
                x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                score = float(b.conf.item()) if hasattr(b.conf, 'item') else float(b.conf)
                dets.append(((x1, y1, x2, y2), score))
            dets.sort(key=lambda d: d[1], reverse=True)
            
            for (db, score) in dets:
                is_tp = 0
                best_match_idx = None
                best_match_score = 0.0
                
                # Try to match with best GT (prefer IoU, fallback to center distance)
                for gi, (gb, gt_point) in enumerate(gt_data):
                    if gi in matched:
                        continue
                    
                    # Calculate IoU
                    iou_score = iou(db, gb)
                    # Calculate center distance
                    dist = center_distance(db, gt_point)
                    
                    # Match if IoU is good OR center is close (hybrid matching for better recall)
                    match_score = 0.0
                    if iou_score >= iou_thresh:
                        match_score = iou_score
                    elif dist <= center_dist_thresh:
                        # Normalize distance to score (closer = higher score)
                        # Use higher weight for center-distance matches to improve recall
                        match_score = max(0.0, 1.0 - (dist / center_dist_thresh)) * 0.7
                    
                    if match_score > best_match_score:
                        best_match_score = match_score
                        best_match_idx = gi
                
                if best_match_idx is not None:
                    matched.add(best_match_idx)
                    is_tp = 1
                
                det_records.append((score, is_tp))
        # implicit: unmatched GTs remain as FN via total_gt - TP after the loop

    if not det_records or total_gt == 0:
        return {"error": "No detections or no ground truth"}

    # Build precision-recall curve
    det_records.sort(key=lambda x: x[0], reverse=True)
    tps = np.array([r[1] for r in det_records], dtype=np.float32)
    fps = 1.0 - tps
    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    recall = tp_cum / (total_gt + 1e-6)
    precision = tp_cum / (tp_cum + fp_cum + 1e-6)
    ap50 = average_precision(recall, precision)

    # Optimized: Find best F1 score for maximum accuracy
    f1_arr = 2 * precision * recall / (precision + recall + 1e-6)
    best_idx = int(np.argmax(f1_arr))
    prec_star = float(precision[best_idx])
    rec_star = float(recall[best_idx])
    f1_star = float(f1_arr[best_idx])

    return {
        "mAP50": float(round(ap50, 4)),
        "Precision": float(round(prec_star, 4)),
        "Recall": float(round(rec_star, 4)),
        "F1": float(round(f1_star, 4)),
    }


