import cv2
import numpy as np
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

WINDOW_SIZE = 64   # local analysis window size (px)
STEP_SIZE   = 32   # step between windows (50% overlap)
Z_CLIP      = 3.0  # z-score clip value

# Weights for fusing the three sub-anomaly maps
W_LAPLACIAN = 0.45
W_NOISE     = 0.30
W_EDGE      = 0.25


def _compute_laplacian_var(patch: np.ndarray) -> float:
    """Laplacian variance of a patch — proxy for local sharpness."""
    return float(np.var(cv2.Laplacian(patch, cv2.CV_64F)))


def _compute_noise_var(patch: np.ndarray) -> float:
    """Variance of the high-frequency residual — proxy for local noise level."""
    residual = patch.astype(np.float64) - cv2.GaussianBlur(patch, (5, 5), 0).astype(np.float64)
    return float(np.var(residual))


def _compute_edge_density(patch: np.ndarray) -> float:
    """Fraction of pixels that are Canny edges."""
    return float(np.sum(cv2.Canny(patch, 30, 100) > 0)) / max(patch.size, 1)


def _sliding_window_map(gray: np.ndarray, edges: np.ndarray, window: int, step: int) -> Dict[str, np.ndarray]:
    """
    Compute per-window Laplacian variance, noise variance, and edge density,
    then upsample each back to full image resolution.
    """
    H, W = gray.shape[:2]
    ys   = sorted(set(list(range(0, H - window + 1, step)) + [max(0, H - window)]))
    xs   = sorted(set(list(range(0, W - window + 1, step)) + [max(0, W - window)]))
    n_y, n_x = len(ys), len(xs)

    lap_grid = np.zeros((n_y, n_x), dtype=np.float32)
    noi_grid = np.zeros((n_y, n_x), dtype=np.float32)
    edg_grid = np.zeros((n_y, n_x), dtype=np.float32)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            patch_g = gray [y:y + window, x:x + window]
            patch_e = edges[y:y + window, x:x + window]
            lap_grid[iy, ix] = _compute_laplacian_var(patch_g)
            noi_grid[iy, ix] = _compute_noise_var(patch_g)
            edg_grid[iy, ix] = float(np.sum(patch_e > 0)) / max(patch_e.size, 1)

    up = lambda g: cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    return {"laplacian": up(lap_grid), "noise": up(noi_grid), "edge": up(edg_grid)}


def _zscore_anomaly(metric_map: np.ndarray, z_clip: float) -> np.ndarray:
    """Convert a metric map to a [0, 1] anomaly map using z-score deviation from median."""
    flat    = metric_map.ravel()
    med     = float(np.median(flat))
    std     = float(np.std(flat))
    z       = np.clip(np.abs(metric_map - med) / (std + 1e-8), 0, z_clip)
    return (z / z_clip).astype(np.float32)


def run_noise_analysis(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Noise and edge inconsistency analysis using a sliding-window approach.

    Measures local Laplacian variance (sharpness), noise residuals, and edge
    density across the image. Regions that deviate significantly from the
    document average are flagged as suspicious.

    Args:
        preprocessed: dict from preprocessing.preprocess_image()

    Returns:
        anomaly_map   : float32 HxW fused anomaly heatmap [0, 1]
        laplacian_map : float32 HxW Laplacian-variance anomaly map
        noise_map     : float32 HxW noise-variance anomaly map
        edge_map      : float32 HxW edge-density anomaly map
        score         : overall noise anomaly score [0, 1]
    """
    gray  = preprocessed["gray"]
    edges = preprocessed["edges"]

    grids = _sliding_window_map(gray, edges, WINDOW_SIZE, STEP_SIZE)

    lap_anomaly = _zscore_anomaly(grids["laplacian"], Z_CLIP)
    noi_anomaly = _zscore_anomaly(grids["noise"],     Z_CLIP)
    edg_anomaly = _zscore_anomaly(grids["edge"],      Z_CLIP)

    anomaly_map = (W_LAPLACIAN * lap_anomaly + W_NOISE * noi_anomaly + W_EDGE * edg_anomaly).astype(np.float32)
    anomaly_map = cv2.GaussianBlur(anomaly_map, (15, 15), 0)
    if anomaly_map.max() > 0:
        anomaly_map /= anomaly_map.max()

    score = float(np.clip(np.percentile(anomaly_map, 90), 0, 1))
    logger.info(f"[Noise] score={score:.3f}")

    return {
        "anomaly_map"  : anomaly_map,
        "laplacian_map": lap_anomaly,
        "noise_map"    : noi_anomaly,
        "edge_map"     : edg_anomaly,
        "score"        : score,
    }
