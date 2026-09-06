import cv2
import numpy as np
import logging
import os
from typing import Dict, List, Tuple, Any, Optional

logger = logging.getLogger(__name__)

# Weights for the three per-region anomaly signals
W_HEIGHT     = 0.35
W_CONFIDENCE = 0.35
W_COLOR      = 0.30

# Regions scoring above this are flagged as suspicious
ANOMALY_THRESHOLD = 0.40


def _try_paddleocr(image_bgr: np.ndarray) -> Optional[Tuple[List, str]]:
    """
    Try OCR with PaddleOCR 3.x.
    Returns (parsed_detections, engine_name) or None if PaddleOCR isn't available.
    """
    try:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        ocr = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        results_raw = ocr.predict(image_bgr)

        parsed: List[Dict] = []
        for page_result in (results_raw or []):
            boxes  = getattr(page_result, "boxes",      None) or []
            texts  = getattr(page_result, "rec_texts",  None) or []
            scores = getattr(page_result, "rec_scores", None) or []
            for box, text, score in zip(boxes, texts, scores):
                pts = [[int(p[0]), int(p[1])] for p in box]
                parsed.append({"box": pts, "text": str(text), "conf": float(score)})

        logger.info(f"[OCR] PaddleOCR returned {len(parsed)} regions.")
        return parsed, "PaddleOCR"

    except Exception as e:
        logger.warning(f"[OCR] PaddleOCR failed: {e}")
        return None


def _try_easyocr(image_bgr: np.ndarray) -> Optional[Tuple[List, str]]:
    """Try OCR with EasyOCR. Returns (parsed_detections, engine_name) or None."""
    try:
        import easyocr
        reader = easyocr.Reader(["en"], verbose=False)
        parsed = []
        for (box, text, conf) in reader.readtext(image_bgr):
            pts = [[int(p[0]), int(p[1])] for p in box]
            parsed.append({"box": pts, "text": str(text), "conf": float(conf)})
        logger.info(f"[OCR] EasyOCR returned {len(parsed)} regions.")
        return parsed, "EasyOCR"
    except Exception as e:
        logger.warning(f"[OCR] EasyOCR failed: {e}")
        return None


def _run_ocr(image_bgr: np.ndarray) -> Tuple[List[Dict], str]:
    """Run PaddleOCR, fall back to EasyOCR if needed. Returns (detections, engine)."""
    for attempt in [_try_paddleocr, _try_easyocr]:
        result = attempt(image_bgr)
        if result is not None:
            parsed, engine = result
            logger.info(f"[OCR] Using {engine}. Detected {len(parsed)} regions.")
            return parsed, engine
    logger.error("[OCR] Both PaddleOCR and EasyOCR unavailable.")
    return [], "none"


def _box_to_rect(box: List) -> Tuple[int, int, int, int]:
    """Convert a 4-point polygon to (x, y, w, h)."""
    pts = np.array(box, dtype=np.int32)
    return cv2.boundingRect(pts)


def _mean_color_in_box(gray: np.ndarray, box: List) -> float:
    """Return mean grayscale intensity inside a text box bounding rect."""
    x, y, w, h = _box_to_rect(box)
    H, W = gray.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, W - x), min(h, H - y)
    if w <= 0 or h <= 0:
        return 128.0
    return float(np.mean(gray[y:y + h, x:x + w]))


def run_ocr_forensics(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    OCR-based text consistency analysis.

    For each detected text region, computes:
      - Height deviation from document median (font-size proxy)
      - OCR confidence penalty (low confidence → suspicious)
      - Grayscale color deviation from document median

    These are combined into a weighted anomaly score and painted into a heatmap.

    Args:
        preprocessed: dict from preprocessing.preprocess_image()

    Returns:
        anomaly_map     : float32 HxW heatmap [0, 1]
        score           : mean anomaly score across all regions
        detections      : list of dicts with box/text/conf/anomaly
        suspicious_boxes: list of (x, y, w, h) for high-anomaly regions
        engine          : which OCR engine was used
    """
    image_bgr = preprocessed["original"]
    gray      = preprocessed["gray"]
    H, W      = gray.shape[:2]

    detections, engine = _run_ocr(image_bgr)
    anomaly_map = np.zeros((H, W), dtype=np.float32)

    if len(detections) < 2:
        return {
            "anomaly_map": anomaly_map, "score": 0.0,
            "detections": detections, "suspicious_boxes": [], "engine": engine,
        }

    heights, colors, confs, rects = [], [], [], []
    for det in detections:
        x, y, w, h = _box_to_rect(det["box"])
        heights.append(h)
        colors.append(_mean_color_in_box(gray, det["box"]))
        confs.append(det["conf"])
        rects.append((x, y, w, h))

    heights = np.array(heights, dtype=np.float32)
    colors  = np.array(colors,  dtype=np.float32)
    confs   = np.array(confs,   dtype=np.float32)

    med_h   = np.median(heights)
    med_col = np.median(colors)

    h_range   = max(heights.max() - heights.min(), 1.0)
    col_range = max(colors.max()  - colors.min(),  1.0)

    height_dev   = np.abs(heights - med_h)   / h_range
    color_dev    = np.abs(colors  - med_col) / col_range
    conf_penalty = 1.0 - confs

    anomaly_scores = np.clip(
        W_HEIGHT * height_dev + W_CONFIDENCE * conf_penalty + W_COLOR * color_dev,
        0, 1
    )

    for i, det in enumerate(detections):
        det["anomaly"] = float(anomaly_scores[i])

    for i, (x, y, w, h) in enumerate(rects):
        x, y = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        anomaly_map[y:y2, x:x2] = np.maximum(anomaly_map[y:y2, x:x2], anomaly_scores[i])

    anomaly_map = cv2.GaussianBlur(anomaly_map, (15, 15), 0)

    suspicious_boxes = [rects[i] for i, det in enumerate(detections) if det["anomaly"] >= ANOMALY_THRESHOLD]
    overall_score    = float(np.mean(anomaly_scores))

    logger.info(f"[OCR] score={overall_score:.3f} | suspicious={len(suspicious_boxes)}/{len(detections)}")

    return {
        "anomaly_map"     : anomaly_map,
        "score"           : overall_score,
        "detections"      : detections,
        "suspicious_boxes": suspicious_boxes,
        "engine"          : engine,
    }
