"""
Module: preprocessing.py
Purpose: Standardized image preprocessing for forensic analysis.

Algorithm:
  - Resize image to a workable resolution while preserving aspect ratio
  - Convert to grayscale using the luminosity formula: Gray = 0.299R + 0.587G + 0.114B
  - Apply Bilateral Filter for edge-preserving denoising
  - Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for local contrast enhancement
  - Perform Canny Edge Detection on the enhanced image

Output: A dictionary with preprocessed image variants used by all forensic modules.
"""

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

    Args:
        image_bgr: Input image in BGR format (as loaded by cv2.imread).
        target_size: Maximum (width, height) for the long edge. Aspect ratio is preserved.

    Returns:
        A dictionary containing:
          - 'original'      : Original BGR image (resized)
          - 'gray'          : Grayscale image
          - 'denoised'      : Bilaterally filtered grayscale
          - 'clahe'         : CLAHE contrast-enhanced grayscale
          - 'edges'         : Canny edge map
          - 'normalized'    : Float64 [0,1] grayscale normalized image
    """
    # ── 1. Resize preserving aspect ratio ──────────────────────────────────────
    h, w = image_bgr.shape[:2]
    max_dim = max(target_size)
    scale = min(max_dim / w, max_dim / h, 1.0)   # Never upscale
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))



    
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    logger.info(f"[Preprocessing] Resized from ({w}x{h}) to ({new_w}x{new_h})")

    # ── 2. Grayscale conversion ─────────────────────────────────────────────────
    # OpenCV uses BGR so weights are: B=0.114, G=0.587, R=0.299
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # ── 3. Bilateral filter (edge-preserving denoising) ─────────────────────────
    # d=9: diameter of each pixel neighborhood
    # sigmaColor=75: filter sigma in color space
    # sigmaSpace=75: filter sigma in coordinate space
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # ── 4. CLAHE contrast enhancement ──────────────────────────────────────────
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(denoised)

    # ── 5. Canny edge detection ─────────────────────────────────────────────────
    edges = cv2.Canny(clahe_img, threshold1=50, threshold2=150)

    # ── 6. Float normalized image ───────────────────────────────────────────────
    normalized = clahe_img.astype(np.float64) / 255.0

    return {
        "original": resized,
        "gray": gray,
        "denoised": denoised,
        "clahe": clahe_img,
        "edges": edges,
        "normalized": normalized,
    }
