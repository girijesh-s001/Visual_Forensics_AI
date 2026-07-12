"""
Module: score_fusion.py
Purpose: Combine normalized anomaly maps from all forensic modules into a
         unified suspicion score and localize suspicious regions.

Algorithm:
  1. Resize all anomaly maps to a common resolution (the original image size).
  2. Normalize each map to [0, 1].
  3. Compute the weighted fusion map:
       Final_Map = w1*M_ocr + w2*M_copy + w3*M_ela + w4*M_noise + w5*M_deep
  4. Apply a binary threshold to obtain a suspicion mask.
  5. Apply morphological operations to clean up noise.
  6. Find connected components / contours to label individual suspicious regions.
  7. Compute an overall document suspicion score.

Mathematics:
  Final_Score = w1*S_ocr + w2*S_copy + w3*S_ela + w4*S_noise + w5*S_deep
  Binary_Mask(x,y) = 1 if Final_Map(x,y) > T  else 0
"""

import cv2
import numpy as np
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)

# ── Default fusion weights (must sum to 1.0) ──────────────────────────────────
DEFAULT_WEIGHTS = {
    "ocr"   : 0.20,
    "copy"  : 0.20,
    "ela"   : 0.10,
    "noise" : 0.10,
    "deep"  : 0.40,
}

# Binary threshold for suspicious region segmentation
DEFAULT_THRESHOLD = 0.40

# Minimum area (px²) to keep a suspicious region
MIN_REGION_AREA = 200


def _normalize_map(m: np.ndarray) -> np.ndarray:
    """Normalize an array to [0, 1] float32."""
    m = m.astype(np.float32)
    mn, mx = m.min(), m.max()
    if mx - mn < 1e-8:
        return np.zeros_like(m)
    return (m - mn) / (mx - mn)


def _resize_to(m: np.ndarray, H: int, W: int) -> np.ndarray:
    """Resize anomaly map to (H, W) using bilinear interpolation."""
    if m.shape[:2] == (H, W):
        return m
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)


def fuse_scores(
    ocr_result   : Dict[str, Any],
    copy_result  : Dict[str, Any],
    ela_result   : Dict[str, Any],
    noise_result : Dict[str, Any],
    deep_result  : Dict[str, Any],
    image_shape  : Tuple[int, int],
    weights      : Dict[str, float] = None,
    threshold    : float            = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    """
    Fuse all module results into a unified forensic decision.

    Args:
        ocr_result   : Output of ocr_forensics.run_ocr_forensics()
        copy_result  : Output of copy_move.run_copy_move()
        ela_result   : Output of ela_analysis.run_ela()
        noise_result : Output of noise_analysis.run_noise_analysis()
        deep_result  : Output of deep_tamper_model.run_deep_tamper()
        image_shape  : (H, W) of the original image
        weights      : Dict with keys 'ocr','copy','ela','noise','deep'
        threshold    : Float [0,1] binary threshold for suspicious mask

    Returns:
        {
          'final_map'        : float32 HxW fused heatmap [0,1],
          'binary_mask'      : uint8 HxW binary mask (0 or 255),
          'suspicious_regions': list of dicts with bbox, area, score, findings,
          'overall_score'    : float [0,1] overall document suspicion score,
          'score_breakdown'  : dict with per-module scalar scores,
          'weights'          : dict of weights used,
          'threshold'        : float threshold used,
        }
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    H, W = image_shape

    # ── 1. Collect and normalize module maps ─────────────────────────────────
    maps = {
        "ocr"  : _normalize_map(_resize_to(ocr_result  ["anomaly_map"], H, W)),
        "copy" : _normalize_map(_resize_to(copy_result ["anomaly_map"], H, W)),
        "ela"  : _normalize_map(_resize_to(ela_result  ["anomaly_map"], H, W)),
        "noise": _normalize_map(_resize_to(noise_result["anomaly_map"], H, W)),
        "deep" : _normalize_map(_resize_to(deep_result ["anomaly_map"], H, W)),
    }
    scores = {
        "ocr"  : ocr_result  ["score"],
        "copy" : copy_result ["score"],
        "ela"  : ela_result  ["score"],
        "noise": noise_result["score"],
        "deep" : deep_result ["score"],
    }

    # ── 2. Weighted fusion map ────────────────────────────────────────────────
    final_map = np.zeros((H, W), dtype=np.float32)
    for key, w in weights.items():
        final_map += float(w) * maps[key]

    # Re-normalize (weights may not sum to exactly 1.0)
    if final_map.max() > 0:
        final_map /= final_map.max()

    # Smooth the final map
    final_map = cv2.GaussianBlur(final_map, (15, 15), 0)

    # ── 3. Overall document suspicion score ───────────────────────────────────
    overall_score = sum(float(weights[k]) * float(scores[k]) for k in weights)
    overall_score = float(np.clip(overall_score, 0, 1))

    # ── 4. Binary mask via threshold ──────────────────────────────────────────
    binary = (final_map >= threshold).astype(np.uint8) * 255

    # Morphological cleanup: opening (remove noise) then closing (fill holes)
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # ── 5. Connected components → suspicious regions ─────────────────────────
    n_labels, label_map, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    suspicious_regions: List[Dict] = []
    for label_id in range(1, n_labels):       # 0 is background
        x, y, w, h, area = (
            int(stats[label_id, cv2.CC_STAT_LEFT]),
            int(stats[label_id, cv2.CC_STAT_TOP]),
            int(stats[label_id, cv2.CC_STAT_WIDTH]),
            int(stats[label_id, cv2.CC_STAT_HEIGHT]),
            int(stats[label_id, cv2.CC_STAT_AREA]),
        )
        if area < MIN_REGION_AREA:
            continue

        # Local mean anomaly score for this region
        region_mask  = (label_map == label_id)
        region_score = float(np.mean(final_map[region_mask]))

        # Determine which forensic layers contributed to this region
        findings = _describe_findings(
            region_mask, maps, scores, weights
        )

        suspicious_regions.append({
            "bbox"    : (x, y, w, h),
            "area"    : area,
            "score"   : region_score,
            "findings": findings,
        })

    # Sort by anomaly score descending
    suspicious_regions.sort(key=lambda r: r["score"], reverse=True)

    logger.info(
        f"[Fusion] Overall={overall_score:.3f} | "
        f"Suspicious regions={len(suspicious_regions)} | "
        f"Threshold={threshold}"
    )

    return {
        "final_map"         : final_map,
        "binary_mask"       : binary,
        "suspicious_regions": suspicious_regions,
        "overall_score"     : overall_score,
        "score_breakdown"   : scores,
        "weights"           : weights,
        "threshold"         : threshold,
    }


def _describe_findings(
    region_mask: np.ndarray,
    maps        : Dict[str, np.ndarray],
    scores      : Dict[str, float],
    weights     : Dict[str, float],
    threshold   : float = 0.35,
) -> List[str]:
    """
    For a given binary region mask, determine which forensic layers had
    significant anomaly values there and generate human-readable explanations.
    """
    layer_labels = {
        "ocr"  : "OCR text appearance inconsistency detected",
        "copy" : "Potential copy-move pattern identified",
        "ela"  : "High JPEG compression artifact anomaly",
        "noise": "Local noise / edge sharpness inconsistency",
        "deep" : "Deep-learning feature distribution anomaly",
    }
    findings = []
    for key, label in layer_labels.items():
        region_val = float(np.mean(maps[key][region_mask]))
        if region_val >= threshold:
            findings.append(label)
    if not findings:
        findings.append("General visual anomaly (multi-layer agreement)")
    return findings
