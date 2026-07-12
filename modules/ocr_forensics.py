"""
Module: ocr_forensics.py
Purpose: OCR-based text consistency analysis for document forensics.

Algorithm:
  - Extract all text regions using PaddleOCR (primary) or EasyOCR (fallback)
  - For each detected text region compute visual properties:
      * Bounding-box height (font size proxy)
      * OCR confidence score
      * Mean text-region color (grayscale intensity)
      * Spacing to neighboring boxes
  - Compute per-region anomaly scores by measuring deviation from the document-wide median
  - Paint an anomaly heatmap: high values = suspicious text regions
  - Return normalized [0,1] score + annotated map + list of suspicious boxes

Mathematics:
  Height Difference   = |h_i - median_height|
  Confidence Penalty  = 1 - confidence_i          (low confidence → suspicious)
  Color Difference    = |mean_color_i - median_color|
  Anomaly_i           = w_h * height_diff_norm
                      + w_c * confidence_penalty
                      + w_col * color_diff_norm
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional

logger = logging.getLogger(__name__)

# ── Weight coefficients for anomaly scoring ─────────────────────────────────────
W_HEIGHT     = 0.35
W_CONFIDENCE = 0.35
W_COLOR      = 0.30

# Anomaly threshold above which a box is considered suspicious
ANOMALY_THRESHOLD = 0.40


def _try_paddleocr(image_bgr: np.ndarray) -> Optional[List]:
    """
    Attempt OCR using PaddleOCR 3.x API.
    Returns normalised list [{box, text, conf}] or None on failure.
    """
    try:
        import os
        # Skip slow connectivity check to model servers
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

        from paddleocr import PaddleOCR

        # PaddleOCR 3.x: use_textline_orientation replaces use_angle_cls
        # show_log and many other old params are removed
        ocr = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,  # skip doc orientation model
            use_doc_unwarping=False,              # skip doc unwarping model
            use_textline_orientation=False,       # skip angle classification
        )

        # PaddleOCR 3.x uses predict() method
        results_raw = ocr.predict(image_bgr)

        parsed: List[Dict] = []
        for page_result in (results_raw or []):
            # page_result is an OCRResult object with attributes:
            # .boxes (list of 4-pt polygons), .rec_texts, .rec_scores
            boxes  = getattr(page_result, "boxes",      None) or []
            texts  = getattr(page_result, "rec_texts",  None) or []
            scores = getattr(page_result, "rec_scores", None) or []

            for box, text, score in zip(boxes, texts, scores):
                # box is numpy array shape (4,2) or list of [x,y]
                pts = [[int(p[0]), int(p[1])] for p in box]
                parsed.append({
                    "box" : pts,
                    "text": str(text),
                    "conf": float(score),
                })

        logger.info(f"[OCR] PaddleOCR 3.x returned {len(parsed)} regions.")
        return parsed if parsed else []

    except Exception as e:
        logger.warning(f"[OCR] PaddleOCR failed: {e}")
        return None


def _try_easyocr(image_bgr: np.ndarray) -> Optional[List]:
    """Attempt OCR using EasyOCR. Returns normalised result list or None on failure."""
    try:
        import easyocr
        reader = easyocr.Reader(["en"], verbose=False)
        raw = reader.readtext(image_bgr)
        # Normalize to PaddleOCR format: [[box, (text, conf)], ...]
        results = []
        for (box, text, conf) in raw:
            # box is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            pts = [[int(p[0]), int(p[1])] for p in box]
            results.append([pts, (text, float(conf))])
        return results
    except Exception as e:
        logger.warning(f"[OCR] EasyOCR failed: {e}")
        return None


def _run_ocr(image_bgr: np.ndarray) -> List[Dict]:
    """
    Run OCR on the image using PaddleOCR first, EasyOCR as fallback.

    Returns a list of dicts:
      {
        'box'    : [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
        'text'   : str,
        'conf'   : float (0-1),
      }
    """
    raw = _try_paddleocr(image_bgr)
    engine = "PaddleOCR"
    if raw is None:
        raw = _try_easyocr(image_bgr)
        engine = "EasyOCR"
    if raw is None:
        logger.error("[OCR] Both PaddleOCR and EasyOCR unavailable.")
        return []

    logger.info(f"[OCR] Using {engine}. Detected {len(raw)} regions.")
    parsed = []
    for item in raw:
        try:
            box, (text, conf) = item[0], item[1]
            parsed.append({"box": box, "text": text, "conf": float(conf)})
        except Exception:
            continue
    return parsed


def _box_to_rect(box: List) -> Tuple[int, int, int, int]:
    """Convert a 4-point polygon box to (x, y, w, h)."""
    pts = np.array(box, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    return x, y, w, h


def _mean_color_in_box(gray: np.ndarray, box: List) -> float:
    """Return mean grayscale intensity inside the bounding rect of a text box."""
    x, y, w, h = _box_to_rect(box)
    H, W = gray.shape[:2]
    x = max(0, x); y = max(0, y)
    w = min(w, W - x); h = min(h, H - y)
    if w <= 0 or h <= 0:
        return 128.0
    roi = gray[y:y+h, x:x+w]
    return float(np.mean(roi))


def _normalize(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-8:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def run_ocr_forensics(
    preprocessed: Dict[str, np.ndarray]
) -> Dict[str, Any]:
    """
    Main entry-point for OCR forensic analysis.

    Args:
        preprocessed: Output dict from preprocessing.preprocess_image()

    Returns:
        {
          'anomaly_map'    : float32 HxW normalized [0,1] anomaly heatmap,
          'score'          : float overall OCR anomaly score [0,1],
          'detections'     : list of dicts with box/text/conf/anomaly,
          'suspicious_boxes': list of (x,y,w,h) for high-anomaly regions,
          'engine'         : str ('PaddleOCR' | 'EasyOCR' | 'none'),
        }
    """
    image_bgr = preprocessed["original"]
    gray       = preprocessed["gray"]
    H, W       = gray.shape[:2]

    # ── Run OCR ────────────────────────────────────────────────────────────────
    detections = _run_ocr(image_bgr)
    engine     = "none"
    if detections:
        try:
            from paddleocr import PaddleOCR
            engine = "PaddleOCR"
        except Exception:
            engine = "EasyOCR"

    anomaly_map = np.zeros((H, W), dtype=np.float32)

    if len(detections) < 2:
        # Not enough text to perform consistency analysis
        return {
            "anomaly_map"     : anomaly_map,
            "score"           : 0.0,
            "detections"      : detections,
            "suspicious_boxes": [],
            "engine"          : engine,
        }

    # ── Compute per-region properties ───────────────────────────────────────────
    heights     = []
    colors      = []
    confs       = []
    rects       = []

    for det in detections:
        x, y, w, h = _box_to_rect(det["box"])
        heights.append(h)
        colors.append(_mean_color_in_box(gray, det["box"]))
        confs.append(det["conf"])
        rects.append((x, y, w, h))

    heights  = np.array(heights,  dtype=np.float32)
    colors   = np.array(colors,   dtype=np.float32)
    confs    = np.array(confs,    dtype=np.float32)

    med_h   = np.median(heights)
    med_col = np.median(colors)

    # Normalized deviation from median
    h_range   = max(heights.max() - heights.min(), 1.0)
    col_range = max(colors.max()  - colors.min(),  1.0)

    height_dev  = np.abs(heights - med_h)   / h_range
    color_dev   = np.abs(colors  - med_col) / col_range
    conf_penalty = 1.0 - confs  # low confidence = high penalty

    anomaly_scores = (
        W_HEIGHT     * height_dev
        + W_CONFIDENCE * conf_penalty
        + W_COLOR      * color_dev
    )
    anomaly_scores = np.clip(anomaly_scores, 0, 1)

    # ── Store anomaly score per detection ────────────────────────────────────
    for i, det in enumerate(detections):
        det["anomaly"] = float(anomaly_scores[i])

    # ── Paint anomaly map ────────────────────────────────────────────────────
    for i, (x, y, w, h) in enumerate(rects):
        x = max(0, x); y = max(0, y)
        x2 = min(W, x+w); y2 = min(H, y+h)
        anomaly_map[y:y2, x:x2] = np.maximum(
            anomaly_map[y:y2, x:x2],
            anomaly_scores[i]
        )

    # Mild Gaussian blur to soften box boundaries
    anomaly_map = cv2.GaussianBlur(anomaly_map, (15, 15), 0)

    # ── Identify suspicious boxes ────────────────────────────────────────────
    suspicious_boxes = []
    for i, det in enumerate(detections):
        if det["anomaly"] >= ANOMALY_THRESHOLD:
            suspicious_boxes.append(rects[i])

    overall_score = float(np.mean(anomaly_scores))

    logger.info(
        f"[OCR Forensics] Score={overall_score:.3f} | "
        f"Suspicious regions={len(suspicious_boxes)}/{len(detections)}"
    )

    return {
        "anomaly_map"     : anomaly_map,
        "score"           : overall_score,
        "detections"      : detections,
        "suspicious_boxes": suspicious_boxes,
        "engine"          : engine,
    }
