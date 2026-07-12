"""
Module: copy_move.py
Purpose: Detect copy-move forgery in document images using ORB feature matching + RANSAC.

Algorithm:
  1. Detect keypoints and ORB binary descriptors across the full image.
  2. Self-match descriptors using BFMatcher with Hamming distance.
  3. Discard matches that are too spatially close (likely the same region).
  4. Use RANSAC to verify that a sufficient set of matches is geometrically
     consistent under a homography transformation.
  5. If verified matches exist, locate source and destination clusters and
     paint a suspicion mask.

Mathematics:
  Hamming Distance D(x,y) = popcount(x XOR y)   (number of differing bits)
  Spatial Distance = sqrt((x1-x2)^2 + (y1-y2)^2)
  RANSAC Homography: H such that p2 ≈ H·p1 for inlier pairs
"""

import cv2
import numpy as np
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
ORB_N_FEATURES       = 5000    # Maximum keypoints to detect
MIN_SPATIAL_DIST     = 40      # px – skip matches between nearby keypoints
MIN_GOOD_MATCHES     = 8       # Minimum good matches to attempt RANSAC
RANSAC_REPROJ_THRESH = 5.0     # pixels – RANSAC reprojection threshold
MIN_INLIERS          = 6       # Minimum RANSAC inliers to flag copy-move
BLOB_RADIUS          = 30      # Radius around each matched keypoint to colour


def _draw_keypoint_blobs(
    mask: np.ndarray,
    points: List[Tuple[float, float]],
    radius: int,
    value: float,
) -> np.ndarray:
    """Paint filled circles around a list of (x,y) points on a float mask."""
    for (x, y) in points:
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(mask, (cx, cy), radius, value, -1)
    return mask


def run_copy_move(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Main entry-point for copy-move forgery detection.

    Args:
        preprocessed: Output dict from preprocessing.preprocess_image()

    Returns:
        {
          'anomaly_map'  : float32 HxW normalized [0,1] suspicion mask,
          'score'        : float overall copy-move suspicion score [0,1],
          'match_pairs'  : list of ((x1,y1),(x2,y2)) inlier match pairs,
          'n_inliers'    : int number of RANSAC inliers,
        }
    """
    gray = preprocessed["gray"]
    H, W = gray.shape[:2]
    anomaly_map = np.zeros((H, W), dtype=np.float32)

    # ── 1. ORB keypoint + descriptor detection ───────────────────────────────
    orb = cv2.ORB_create(nfeatures=ORB_N_FEATURES, scaleFactor=1.2, nlevels=8)
    kps, descs = orb.detectAndCompute(gray, None)

    if descs is None or len(kps) < MIN_GOOD_MATCHES:
        logger.info("[CopyMove] Too few keypoints detected.")
        return {"anomaly_map": anomaly_map, "score": 0.0,
                "match_pairs": [], "n_inliers": 0}

    logger.info(f"[CopyMove] Detected {len(kps)} keypoints.")

    # ── 2. Self-matching with BFMatcher (Hamming distance) ───────────────────
    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(descs, descs, k=2)

    # ── 3. Filter: discard self-matches and spatially close matches ──────────
    good_matches: List[Tuple[int, int]] = []
    for m_pair in matches:
        if len(m_pair) < 2:
            continue
        m, n = m_pair[0], m_pair[1]
        # Skip exact self-match
        if m.trainIdx == m.queryIdx:
            m, n = n, m_pair[0] if m_pair[0].trainIdx != m_pair[0].queryIdx else n
        if m.queryIdx == m.trainIdx:
            continue
        # Lowe's ratio test
        if m.distance >= 0.75 * n.distance:
            continue
        # Spatial distance filter
        p1 = kps[m.queryIdx].pt
        p2 = kps[m.trainIdx].pt
        sp_dist = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
        if sp_dist < MIN_SPATIAL_DIST:
            continue
        good_matches.append((m.queryIdx, m.trainIdx))

    logger.info(f"[CopyMove] Good matches after filtering: {len(good_matches)}")

    if len(good_matches) < MIN_GOOD_MATCHES:
        return {"anomaly_map": anomaly_map, "score": 0.0,
                "match_pairs": [], "n_inliers": 0}

    # ── 4. RANSAC homography verification ────────────────────────────────────
    src_pts = np.float32([kps[i].pt for (i, _) in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kps[j].pt for (_, j) in good_matches]).reshape(-1, 1, 2)

    _, mask = cv2.findHomography(
        src_pts, dst_pts,
        cv2.RANSAC,
        RANSAC_REPROJ_THRESH
    )

    if mask is None:
        return {"anomaly_map": anomaly_map, "score": 0.0,
                "match_pairs": [], "n_inliers": 0}

    inlier_mask = mask.ravel().astype(bool)
    n_inliers   = int(inlier_mask.sum())
    logger.info(f"[CopyMove] RANSAC inliers: {n_inliers}")

    if n_inliers < MIN_INLIERS:
        return {"anomaly_map": anomaly_map, "score": 0.0,
                "match_pairs": [], "n_inliers": n_inliers}

    # ── 5. Build suspicion mask ────────────────────────────────────────────────
    inlier_indices = np.where(inlier_mask)[0]
    src_cluster: List[Tuple[float, float]] = []
    dst_cluster: List[Tuple[float, float]] = []
    pair_list  : List[Tuple] = []

    for idx in inlier_indices:
        qi, ti      = good_matches[idx]
        pt1         = kps[qi].pt
        pt2         = kps[ti].pt
        src_cluster.append(pt1)
        dst_cluster.append(pt2)
        pair_list.append((pt1, pt2))

    _draw_keypoint_blobs(anomaly_map, src_cluster, BLOB_RADIUS, 0.7)
    _draw_keypoint_blobs(anomaly_map, dst_cluster, BLOB_RADIUS, 1.0)

    # Gaussian blur to smooth blobs
    anomaly_map = cv2.GaussianBlur(anomaly_map, (31, 31), 0)
    if anomaly_map.max() > 0:
        anomaly_map /= anomaly_map.max()

    # Overall score: scaled by inlier count relative to MIN needed
    raw_score = min(1.0, (n_inliers - MIN_INLIERS) / max(50, n_inliers))
    score     = float(np.clip(raw_score + 0.3, 0, 1)) if n_inliers >= MIN_INLIERS else 0.0

    logger.info(f"[CopyMove] Score={score:.3f} | Inliers={n_inliers}")

    return {
        "anomaly_map" : anomaly_map,
        "score"       : score,
        "match_pairs" : pair_list,
        "n_inliers"   : n_inliers,
    }
