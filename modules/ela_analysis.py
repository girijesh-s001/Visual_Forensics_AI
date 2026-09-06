import cv2
import numpy as np
import io
import logging
from typing import Dict, Any
from PIL import Image

logger = logging.getLogger(__name__)

ELA_QUALITY  = 90   # JPEG quality for recompression
ELA_AMPLIFY  = 10   # amplification factor for visualization
Z_SCORE_CLIP = 3.0  # clip z-scores beyond this value


def _compress_decompress(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    """Save image as JPEG at the given quality and reload it. Returns BGR uint8."""
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    arr = np.array(Image.open(buf).convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def run_ela(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Error Level Analysis — detects JPEG compression inconsistencies.

    Recompresses the image at a fixed quality, diffs it against the original,
    and flags areas with unusually high or low ELA response.

    Args:
        preprocessed: dict from preprocessing.preprocess_image()

    Returns:
        ela_raw    : uint8 HxW amplified ELA grayscale image
        anomaly_map: float32 HxW heatmap [0, 1]
        score      : overall ELA anomaly score [0, 1]
    """
    image_bgr    = preprocessed["original"]
    recompressed = _compress_decompress(image_bgr, ELA_QUALITY)

    # Per-channel absolute difference, then amplify
    ela_diff      = np.abs(image_bgr.astype(np.int16) - recompressed.astype(np.int16)).astype(np.float32)
    ela_amplified = np.clip(ela_diff * ELA_AMPLIFY, 0, 255).astype(np.uint8)
    ela_gray      = cv2.cvtColor(ela_amplified, cv2.COLOR_BGR2GRAY)

    # Z-score anomaly map
    ela_float   = ela_gray.astype(np.float32)
    mean_ela    = float(np.mean(ela_float))
    std_ela     = float(np.std(ela_float))
    z_score     = np.clip(np.abs(ela_float - mean_ela) / (std_ela + 1e-6), 0, Z_SCORE_CLIP)
    anomaly_map = cv2.GaussianBlur((z_score / Z_SCORE_CLIP).astype(np.float32), (11, 11), 0)

    score = float(np.clip(np.percentile(anomaly_map, 95), 0, 1))
    logger.info(f"[ELA] mean={mean_ela:.2f} std={std_ela:.2f} score={score:.3f}")

    return {"ela_raw": ela_gray, "anomaly_map": anomaly_map, "score": score}
