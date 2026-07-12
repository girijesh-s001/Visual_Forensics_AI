"""
Module: ela_analysis.py
Purpose: Error Level Analysis (ELA) for detecting JPEG compression artifact inconsistencies.

Algorithm:
  1. Save the original image to an in-memory buffer at a fixed JPEG quality (default 90).
  2. Reload the recompressed image.
  3. Compute pixel-wise absolute difference: ELA(x,y) = |Original(x,y) - Recompressed(x,y)|
  4. Convert to grayscale and amplify by a scaling factor for visualization.
  5. Areas with abnormally high or abnormally low ELA response compared to the document
     median are flagged as potentially manipulated.

Mathematics:
  ELA_raw(x,y)     = |I_orig(x,y) - I_recomp(x,y)|
  ELA_display(x,y) = clip(alpha * ELA_raw(x,y), 0, 255)
  Anomaly(x,y)     = | ELA_gray(x,y) - median(ELA_gray) | / (std(ELA_gray) + epsilon)

Caveats:
  - ELA is most meaningful for JPEG-sourced images.
  - PNG images are first converted to JPEG internally for the analysis.
  - ELA is supporting forensic evidence, not a standalone proof.
"""

import cv2
import numpy as np
import io
import logging
from typing import Dict, Any
from PIL import Image

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
ELA_QUALITY       = 90    # JPEG quality for recompression
ELA_AMPLIFY       = 10    # Visual amplification factor (alpha)
Z_SCORE_CLIP      = 3.0   # Clip z-scores beyond this value


def _compress_decompress(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    """
    Save image as JPEG at given quality and reload it.
    Returns the recompressed image in BGR uint8.
    """
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    pil_recomp = Image.open(buf).convert("RGB")
    arr = np.array(pil_recomp)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def run_ela(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Main entry-point for ELA analysis.

    Args:
        preprocessed: Output dict from preprocessing.preprocess_image()

    Returns:
        {
          'ela_raw'    : uint8 HxW amplified ELA grayscale image,
          'anomaly_map': float32 HxW normalized [0,1] anomaly heatmap,
          'score'      : float overall ELA anomaly score [0,1],
        }
    """
    image_bgr = preprocessed["original"]
    H, W      = image_bgr.shape[:2]

    # ── 1. Recompress and diff ──────────────────────────────────────────────
    recompressed = _compress_decompress(image_bgr, ELA_QUALITY)

    # Absolute difference (per channel)
    ela_diff = cv2.absdiff(image_bgr.astype(np.int16),
                           recompressed.astype(np.int16))
    ela_diff = np.abs(ela_diff).astype(np.float32)

    # ── 2. Amplify and convert to grayscale display ─────────────────────────
    ela_amplified = np.clip(ela_diff * ELA_AMPLIFY, 0, 255).astype(np.uint8)
    ela_gray      = cv2.cvtColor(ela_amplified, cv2.COLOR_BGR2GRAY)

    # ── 3. Compute anomaly map via z-score deviation ────────────────────────
    ela_float  = ela_gray.astype(np.float32)
    mean_ela   = float(np.mean(ela_float))
    std_ela    = float(np.std(ela_float))
    epsilon    = 1e-6

    # Z-score: how many standard deviations each pixel is from the mean
    z_score    = np.abs(ela_float - mean_ela) / (std_ela + epsilon)
    z_score    = np.clip(z_score, 0, Z_SCORE_CLIP)

    # Normalize to [0,1]
    anomaly_map = (z_score / Z_SCORE_CLIP).astype(np.float32)

    # Smooth the anomaly map
    anomaly_map = cv2.GaussianBlur(anomaly_map, (11, 11), 0)

    # ── 4. Overall score ────────────────────────────────────────────────────
    # Use 95th-percentile anomaly level as the overall score
    score = float(np.percentile(anomaly_map, 95))
    score = float(np.clip(score, 0, 1))

    logger.info(
        f"[ELA] mean={mean_ela:.2f} std={std_ela:.2f} "
        f"score={score:.3f}"
    )

    return {
        "ela_raw"    : ela_gray,
        "anomaly_map": anomaly_map,
        "score"      : score,
    }
