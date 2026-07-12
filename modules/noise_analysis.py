"""
Module: noise_analysis.py
Purpose: Detect noise and edge inconsistencies that indicate local image manipulation.

Algorithm:
  - Divide the image into a grid of local windows.
  - For each window compute:
      * Local Laplacian Variance  → sharpness/blur proxy
      * Local Intensity Variance  → noise proxy
      * Edge Density              → count of Canny edge pixels per unit area
  - Build full-resolution maps for each metric by upsampling the per-window values.
  - Compute an anomaly map as the absolute z-score deviation of each metric from
    the document-wide median.
  - Fuse the three anomaly maps into a single noise/edge inconsistency map.

Mathematics:
  Laplacian Variance(w) = Var(∇²I_w)
  Noise Variance(w)     = Var(I_w - GaussianBlur(I_w))
  Edge Density(w)       = count(Canny pixels in w) / area(w)
  Anomaly(w)            = | metric(w) - median(metric) | / (std(metric) + ε)
"""

import cv2
import numpy as np
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
WINDOW_SIZE  = 64    # Size of each local analysis window in pixels
STEP_SIZE    = 32    # Step between windows (50% overlap)
Z_CLIP       = 3.0   # Clip z-scores beyond this value

# Fusion weights for the three sub-maps
W_LAPLACIAN   = 0.45
W_NOISE       = 0.30
W_EDGE        = 0.25


def _compute_laplacian_var(patch: np.ndarray) -> float:
    """Variance of the Laplacian of the patch (sharpness measure)."""
    lap = cv2.Laplacian(patch, cv2.CV_64F)
    return float(np.var(lap))


def _compute_noise_var(patch: np.ndarray) -> float:
    """Variance of the high-frequency residual (noise measure)."""
    blurred  = cv2.GaussianBlur(patch, (5, 5), 0)
    residual = patch.astype(np.float64) - blurred.astype(np.float64)
    return float(np.var(residual))


def _compute_edge_density(patch: np.ndarray) -> float:
    """Fraction of pixels that are Canny edges."""
    edges = cv2.Canny(patch, 30, 100)
    return float(np.sum(edges > 0)) / max(patch.size, 1)


def _sliding_window_map(
    gray   : np.ndarray,
    edges  : np.ndarray,
    window : int,
    step   : int,
) -> Dict[str, np.ndarray]:
    """
    Compute per-window metrics and return full-resolution maps by nearest-neighbour upsampling.
    """
    H, W = gray.shape[:2]
    ys   = list(range(0, H - window + 1, step)) + [max(0, H - window)]
    xs   = list(range(0, W - window + 1, step)) + [max(0, W - window)]
    # Deduplicate
    ys   = sorted(set(ys))
    xs   = sorted(set(xs))

    n_y, n_x = len(ys), len(xs)
    lap_grid  = np.zeros((n_y, n_x), dtype=np.float32)
    noi_grid  = np.zeros((n_y, n_x), dtype=np.float32)
    edg_grid  = np.zeros((n_y, n_x), dtype=np.float32)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            patch_g = gray [y:y+window, x:x+window]
            patch_e = edges[y:y+window, x:x+window]
            lap_grid[iy, ix] = _compute_laplacian_var(patch_g)
            noi_grid[iy, ix] = _compute_noise_var(patch_g)
            edg_grid[iy, ix] = float(np.sum(patch_e > 0)) / max(patch_e.size, 1)

    # Upsample grids back to full image size
    def upsample(grid: np.ndarray) -> np.ndarray:
        return cv2.resize(grid, (W, H), interpolation=cv2.INTER_LINEAR)

    return {
        "laplacian": upsample(lap_grid),
        "noise"    : upsample(noi_grid),
        "edge"     : upsample(edg_grid),
    }


def _zscore_anomaly(metric_map: np.ndarray, z_clip: float) -> np.ndarray:
    """Convert a metric map to a [0,1] anomaly map using z-score deviation."""
    flat    = metric_map.ravel()
    med     = float(np.median(flat))
    std     = float(np.std(flat))
    epsilon = 1e-8
    z       = np.abs(metric_map - med) / (std + epsilon)
    z       = np.clip(z, 0, z_clip)
    return (z / z_clip).astype(np.float32)


def run_noise_analysis(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Main entry-point for noise and edge inconsistency analysis.

    Args:
        preprocessed: Output dict from preprocessing.preprocess_image()

    Returns:
        {
          'anomaly_map'    : float32 HxW normalized [0,1] anomaly heatmap,
          'laplacian_map'  : float32 HxW laplacian-variance anomaly map,
          'noise_map'      : float32 HxW noise-variance anomaly map,
          'edge_map'       : float32 HxW edge-density anomaly map,
          'score'          : float overall noise anomaly score [0,1],
        }
    """
    gray  = preprocessed["gray"]
    edges = preprocessed["edges"]
    H, W  = gray.shape[:2]

    # ── Sliding-window metric maps ──────────────────────────────────────────
    grids = _sliding_window_map(gray, edges, WINDOW_SIZE, STEP_SIZE)

    # ── Per-metric anomaly maps ─────────────────────────────────────────────
    lap_anomaly  = _zscore_anomaly(grids["laplacian"], Z_CLIP)
    noi_anomaly  = _zscore_anomaly(grids["noise"],     Z_CLIP)
    edg_anomaly  = _zscore_anomaly(grids["edge"],      Z_CLIP)

    # ── Fused anomaly map ───────────────────────────────────────────────────
    anomaly_map = (
        W_LAPLACIAN * lap_anomaly
        + W_NOISE   * noi_anomaly
        + W_EDGE    * edg_anomaly
    ).astype(np.float32)

    # Smooth and re-normalize
    anomaly_map = cv2.GaussianBlur(anomaly_map, (15, 15), 0)
    if anomaly_map.max() > 0:
        anomaly_map = anomaly_map / anomaly_map.max()

    # ── Overall score ───────────────────────────────────────────────────────
    score = float(np.percentile(anomaly_map, 90))
    score = float(np.clip(score, 0, 1))

    logger.info(f"[NoiseAnalysis] Score={score:.3f}")

    return {
        "anomaly_map"  : anomaly_map,
        "laplacian_map": lap_anomaly,
        "noise_map"    : noi_anomaly,
        "edge_map"     : edg_anomaly,
        "score"        : score,
    }
