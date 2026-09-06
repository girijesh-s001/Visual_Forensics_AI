import cv2
import numpy as np
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)

# Fusion weights — should sum to 1.0
DEFAULT_WEIGHTS = {
    "ocr"  : 0.20,
    "copy" : 0.20,
    "ela"  : 0.10,
    "noise": 0.10,
    "deep" : 0.40,
}

DEFAULT_THRESHOLD = 0.40  # binary threshold for suspicious region mask
MIN_REGION_AREA   = 200   # min area (px²) to keep a suspicious region


def _normalize_map(m: np.ndarray) -> np.ndarray:
    """Normalize an array to [0, 1] float32."""
    m = m.astype(np.float32)
    mn, mx = m.min(), m.max()
    return np.zeros_like(m) if mx - mn < 1e-8 else (m - mn) / (mx - mn)


def _resize_to(m: np.ndarray, H: int, W: int) -> np.ndarray:
    """Resize anomaly map to (H, W) with bilinear interpolation."""
    return m if m.shape[:2] == (H, W) else cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)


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
        ocr_result   : output of ocr_forensics.run_ocr_forensics()
        copy_result  : output of copy_move.run_copy_move()
        ela_result   : output of ela_analysis.run_ela()
        noise_result : output of noise_analysis.run_noise_analysis()
        deep_result  : output of deep_tamper_model.run_deep_tamper()
        image_shape  : (H, W) of the original image
        weights      : per-module weights dict; defaults to DEFAULT_WEIGHTS
        threshold    : binary threshold for the suspicious mask

    Returns:
        final_map         : float32 HxW fused heatmap [0, 1]
        binary_mask       : uint8 HxW mask (0 or 255)
        suspicious_regions: list of dicts with bbox, area, score, findings
        overall_score     : float [0, 1] document suspicion score
        score_breakdown   : per-module scalar scores
        weights           : weights used
        threshold         : threshold used
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    H, W = image_shape

    # 1. Collect, resize and normalize each module's anomaly map
    module_results = {
        "ocr"  : ocr_result,
        "copy" : copy_result,
        "ela"  : ela_result,
        "noise": noise_result,
        "deep" : deep_result,
    }
    maps   = {k: _normalize_map(_resize_to(v["anomaly_map"], H, W)) for k, v in module_results.items()}
    scores = {k: v["score"] for k, v in module_results.items()}

    # 2. Weighted fusion
    final_map = sum(float(weights[k]) * maps[k] for k in weights).astype(np.float32)
    if final_map.max() > 0:
        final_map /= final_map.max()
    final_map = cv2.GaussianBlur(final_map, (15, 15), 0)

    # 3. Overall document suspicion score
    overall_score = float(np.clip(sum(float(weights[k]) * float(scores[k]) for k in weights), 0, 1))

    # 4. Binary mask via threshold + morphological cleanup
    binary = (final_map >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 5. Connected components → suspicious regions
    n_labels, label_map, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    suspicious_regions: List[Dict] = []
    for label_id in range(1, n_labels):  # 0 is background
        x    = int(stats[label_id, cv2.CC_STAT_LEFT])
        y    = int(stats[label_id, cv2.CC_STAT_TOP])
        w    = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h    = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < MIN_REGION_AREA:
            continue
        region_mask  = (label_map == label_id)
        region_score = float(np.mean(final_map[region_mask]))
        suspicious_regions.append({
            "bbox"    : (x, y, w, h),
            "area"    : area,
            "score"   : region_score,
            "findings": _describe_findings(region_mask, maps, scores, weights),
        })

    suspicious_regions.sort(key=lambda r: r["score"], reverse=True)

    logger.info(
        f"[Fusion] overall={overall_score:.3f} | "
        f"regions={len(suspicious_regions)} | threshold={threshold}"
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
    Identify which forensic layers had significant anomaly values in this region
    and return human-readable labels for each.
    """
    layer_labels = {
        "ocr"  : "OCR text appearance inconsistency detected",
        "copy" : "Potential copy-move pattern identified",
        "ela"  : "High JPEG compression artifact anomaly",
        "noise": "Local noise / edge sharpness inconsistency",
        "deep" : "Deep-learning feature distribution anomaly",
    }
    findings = [
        label for key, label in layer_labels.items()
        if float(np.mean(maps[key][region_mask])) >= threshold
    ]
    return findings or ["General visual anomaly (multi-layer agreement)"]
