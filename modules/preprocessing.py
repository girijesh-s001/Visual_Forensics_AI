import cv2
import numpy as np
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


def preprocess_image(
    image_bgr: np.ndarray,
    target_size: Tuple[int, int] = (1024, 1024),
) -> Dict[str, np.ndarray]:
    """
    Preprocess a BGR document image for forensic analysis.

    Steps: resize → grayscale → bilateral denoise → CLAHE → Canny edges → float normalize.

    Args:
        image_bgr  : Input BGR image (as loaded by cv2.imread).
        target_size: Max (width, height) for the long edge; aspect ratio is preserved.

    Returns dict with keys:
        original   : BGR image (resized)
        gray       : grayscale
        denoised   : bilaterally filtered grayscale
        clahe      : CLAHE contrast-enhanced grayscale
        edges      : Canny edge map
        normalized : float64 [0, 1] grayscale
    """
    h, w    = image_bgr.shape[:2]
    max_dim = max(target_size)
    scale   = min(max_dim / w, max_dim / h, 1.0)  # never upscale
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    logger.info(f"[Preprocessing] {w}x{h} → {new_w}x{new_h}")

    gray      = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    denoised  = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    clahe_img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    edges     = cv2.Canny(clahe_img, threshold1=50, threshold2=150)
    normalized = clahe_img.astype(np.float64) / 255.0

    return {
        "original"  : resized,
        "gray"      : gray,
        "denoised"  : denoised,
        "clahe"     : clahe_img,
        "edges"     : edges,
        "normalized": normalized,
    }
