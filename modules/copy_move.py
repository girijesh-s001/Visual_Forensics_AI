import cv2
import numpy as np
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)

ORB_N_FEATURES       = 5000
MIN_SPATIAL_DIST     = 40      # skip matches between nearby keypoints (px)
MIN_GOOD_MATCHES     = 8
RANSAC_REPROJ_THRESH = 5.0     # pixels
MIN_INLIERS          = 6
BLOB_RADIUS          = 30      # fill radius around each matched keypoint


def _draw_keypoint_blobs(mask, points, radius, value):
    """Paint filled circles at the given (x, y) points on a float mask."""
    for (x, y) in points:
        cv2.circle(mask, (int(round(x)), int(round(y))), radius, value, -1)
    return mask


def run_copy_move(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Copy-move forgery detection using ORB feature matching + RANSAC.

    Steps:
      1. Detect keypoints and ORB binary descriptors.
      2. Self-match with BFMatcher (Hamming distance).
      3. Filter out self-matches and spatially close pairs.
      4. RANSAC homography verification.
      5. Build suspicion mask from inlier clusters.

    Args:
        preprocessed: dict from preprocessing.preprocess_image()

    Returns:
        anomaly_map : float32 HxW suspicion mask [0, 1]
        score       : overall copy-move score [0, 1]
        match_pairs : list of ((x1,y1), (x2,y2)) inlier pairs
        n_inliers   : number of RANSAC inliers
    """
    gray = preprocessed["gray"]
    H, W = gray.shape[:2]
    anomaly_map = np.zeros((H, W), dtype=np.float32)
    empty = {"anomaly_map": anomaly_map, "score": 0.0, "match_pairs": [], "n_inliers": 0}

    # 1. ORB keypoint + descriptor detection
    orb = cv2.ORB_create(nfeatures=ORB_N_FEATURES, scaleFactor=1.2, nlevels=8)
    kps, descs = orb.detectAndCompute(gray, None)

    if descs is None or len(kps) < MIN_GOOD_MATCHES:
        logger.info("[CopyMove] Too few keypoints detected.")
        return empty

    logger.info(f"[CopyMove] Detected {len(kps)} keypoints.")

    # 2. Self-matching
    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(descs, descs, k=2)

    # 3. Filter: drop self-matches and spatially close pairs
    good_matches: List[Tuple[int, int]] = []
    for m_pair in matches:
        if len(m_pair) < 2:
            continue
        m, n = m_pair[0], m_pair[1]
        if m.trainIdx == m.queryIdx:
            m, n = n, m_pair[0] if m_pair[0].trainIdx != m_pair[0].queryIdx else n
        if m.queryIdx == m.trainIdx:
            continue
        if m.distance >= 0.75 * n.distance:
            continue
        p1, p2  = kps[m.queryIdx].pt, kps[m.trainIdx].pt
        sp_dist = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
        if sp_dist < MIN_SPATIAL_DIST:
            continue
        good_matches.append((m.queryIdx, m.trainIdx))

    logger.info(f"[CopyMove] Good matches after filtering: {len(good_matches)}")

    if len(good_matches) < MIN_GOOD_MATCHES:
        return {**empty, "n_inliers": 0}

    # 4. RANSAC homography verification
    src_pts = np.float32([kps[i].pt for (i, _) in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kps[j].pt for (_, j) in good_matches]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_REPROJ_THRESH)

    if mask is None:
        return empty

    inlier_mask = mask.ravel().astype(bool)
    n_inliers   = int(inlier_mask.sum())
    logger.info(f"[CopyMove] RANSAC inliers: {n_inliers}")

    if n_inliers < MIN_INLIERS:
        return {**empty, "n_inliers": n_inliers}

    # 5. Build suspicion mask from inlier clusters
    src_cluster, dst_cluster, pair_list = [], [], []
    for idx in np.where(inlier_mask)[0]:
        qi, ti = good_matches[idx]
        pt1, pt2 = kps[qi].pt, kps[ti].pt
        src_cluster.append(pt1)
        dst_cluster.append(pt2)
        pair_list.append((pt1, pt2))

    _draw_keypoint_blobs(anomaly_map, src_cluster, BLOB_RADIUS, 0.7)
    _draw_keypoint_blobs(anomaly_map, dst_cluster, BLOB_RADIUS, 1.0)

    anomaly_map = cv2.GaussianBlur(anomaly_map, (31, 31), 0)
    if anomaly_map.max() > 0:
        anomaly_map /= anomaly_map.max()

    raw_score = min(1.0, (n_inliers - MIN_INLIERS) / max(50, n_inliers))
    score     = float(np.clip(raw_score + 0.3, 0, 1)) if n_inliers >= MIN_INLIERS else 0.0

    logger.info(f"[CopyMove] score={score:.3f} | inliers={n_inliers}")

    return {
        "anomaly_map": anomaly_map,
        "score"      : score,
        "match_pairs": pair_list,
        "n_inliers"  : n_inliers,
    }
