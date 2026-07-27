"""
Module: visualization.py
Purpose: Generate all visual outputs for the forensic report.

Provides functions to:
  - Apply a colormap heatmap overlay on an image
  - Draw bounding boxes with labels
  - Draw copy-move match lines
  - Compose a final annotated image
  - Convert OpenCV BGR arrays to RGB for Streamlit display
  - Draw forensic crime-region highlights on the original image
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple, Dict, Any, Optional


# ── Color constants (BGR) ────────────────────────────────────────────────────
COLOR_RED    = (0,   0,   255)
COLOR_ORANGE = (0,   165, 255)
COLOR_YELLOW = (0,   255, 255)
COLOR_CYAN   = (255, 255, 0)
COLOR_GREEN  = (0,   255, 0)

SEVERITY_COLORS = {
    "high"  : COLOR_RED,
    "medium": COLOR_ORANGE,
    "low"   : COLOR_YELLOW,
}


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB for matplotlib / Streamlit display."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def apply_heatmap_overlay(
    image_bgr  : np.ndarray,
    anomaly_map: np.ndarray,
    alpha       : float = 0.55,
    colormap    : int   = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlay a normalized [0,1] anomaly map as a colorized heatmap on an image.

    Args:
        image_bgr  : Base BGR image.
        anomaly_map: Float32 HxW map in [0, 1].
        alpha      : Heatmap opacity (0=invisible, 1=fully opaque heatmap).
        colormap   : OpenCV colormap identifier.

    Returns:
        BGR image with heatmap overlay.
    """
    H, W = image_bgr.shape[:2]
    heat = cv2.resize(anomaly_map, (W, H), interpolation=cv2.INTER_LINEAR)
    heat = np.clip(heat, 0, 1)
    heat_u8  = (heat * 255).astype(np.uint8)
    heat_col = cv2.applyColorMap(heat_u8, colormap)
    blended  = cv2.addWeighted(image_bgr, 1 - alpha, heat_col, alpha, 0)
    return blended


def draw_suspicious_boxes(
    image_bgr         : np.ndarray,
    suspicious_regions: List[Dict],
    show_score        : bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes around suspicious regions with score labels.

    Args:
        image_bgr          : Base BGR image.
        suspicious_regions : List of region dicts from score_fusion.fuse_scores().
        show_score         : Whether to overlay the suspicion score.

    Returns:
        Annotated BGR image.
    """
    out = image_bgr.copy()
    for i, region in enumerate(suspicious_regions):
        x, y, w, h = region["bbox"]
        score       = region["score"]

        # Color by severity
        if score >= 0.65:
            color = COLOR_RED
            label = f"R{i+1} HIGH {score*100:.0f}%"
        elif score >= 0.40:
            color = COLOR_ORANGE
            label = f"R{i+1} MED {score*100:.0f}%"
        else:
            color = COLOR_YELLOW
            label = f"R{i+1} LOW {score*100:.0f}%"

        # Rectangle
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)

        if show_score:
            # Background pill for label readability
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x, y - th - 8), (x + tw + 6, y), color, -1)
            cv2.putText(
                out, label,
                (x + 3, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
            )
    return out


def draw_forensic_highlight(
    image_bgr         : np.ndarray,
    suspicious_regions: List[Dict],
    final_map         : np.ndarray,
    overall_score     : float,
    verdict           : str,
) -> np.ndarray:
    """
    Draw a comprehensive forensic highlight on the original image.
    Shows suspicious regions with glowing colored overlays and detailed labels.

    Args:
        image_bgr          : Base BGR image (original).
        suspicious_regions : List of region dicts from fuse_scores().
        final_map          : Fused float32 HxW anomaly map [0, 1].
        overall_score      : Overall suspicion score [0, 1].
        verdict            : Verdict string (e.g. 'HIGH SUSPICION').

    Returns:
        Annotated BGR image.
    """
    H, W = image_bgr.shape[:2]
    out = image_bgr.copy()

    # ── Blend a subtle heatmap tint so anomaly regions glow ─────────────────
    heat = cv2.resize(final_map, (W, H), interpolation=cv2.INTER_LINEAR)
    heat = np.clip(heat, 0, 1)
    heat_u8 = (heat * 255).astype(np.uint8)
    heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    # Only blend where anomaly is significant (> 0.3)
    blend_mask = (heat > 0.30).astype(np.float32)
    blend_mask_3 = np.stack([blend_mask] * 3, axis=-1)
    out = (out.astype(np.float32) * (1 - 0.35 * blend_mask_3)
           + heat_col.astype(np.float32) * 0.35 * blend_mask_3).astype(np.uint8)

    # ── Draw region boxes with thick glow effect ─────────────────────────────
    for i, region in enumerate(suspicious_regions):
        x, y, w, h = region["bbox"]
        score       = region["score"]
        findings    = region.get("findings", [])

        if score >= 0.65:
            color       = (0, 0, 255)        # Red (BGR)
            glow_color  = (0, 0, 180)
            severity    = "HIGH"
        elif score >= 0.40:
            color       = (0, 140, 255)      # Orange
            glow_color  = (0, 100, 200)
            severity    = "MEDIUM"
        else:
            color       = (0, 220, 220)      # Yellow
            glow_color  = (0, 160, 160)
            severity    = "LOW"

        # Outer glow (thick, semi-transparent feel via multiple rects)
        for thickness in [6, 4]:
            cv2.rectangle(out, (x - 1, y - 1), (x + w + 1, y + h + 1),
                          glow_color, thickness)
        # Inner crisp box
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

        # Corner tick marks for a forensic scanner aesthetic
        tick = min(20, w // 4, h // 4)
        for (px, py, dx, dy) in [
            (x, y, 1, 1), (x+w, y, -1, 1),
            (x, y+h, 1, -1), (x+w, y+h, -1, -1)
        ]:
            cv2.line(out, (px, py), (px + dx * tick, py), color, 3)
            cv2.line(out, (px, py), (px, py + dy * tick), color, 3)

        # ── Region label ─────────────────────────────────────────────────────
        label_main = f"REGION {i+1}  [{severity}]  {score*100:.1f}%"
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness_txt = 1

        (tw, th), _ = cv2.getTextSize(label_main, font, font_scale, thickness_txt)
        label_y = y - 10 if y - 10 > th + 4 else y + h + th + 10

        # Dark background pill
        cv2.rectangle(out,
                      (x, label_y - th - 6),
                      (x + tw + 10, label_y + 4),
                      (10, 10, 20), -1)
        cv2.rectangle(out,
                      (x, label_y - th - 6),
                      (x + tw + 10, label_y + 4),
                      color, 1)
        cv2.putText(out, label_main,
                    (x + 5, label_y),
                    font, font_scale, color, thickness_txt, cv2.LINE_AA)

        # First finding as sub-label
        if findings:
            finding_txt = findings[0][:55]
            (fw, fh), _ = cv2.getTextSize(finding_txt, font, 0.40, 1)
            fy = label_y + fh + 6
            cv2.rectangle(out,
                          (x, fy - fh - 4),
                          (x + fw + 8, fy + 2),
                          (10, 10, 20), -1)
            cv2.putText(out, finding_txt,
                        (x + 4, fy),
                        font, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Overall verdict banner at bottom ─────────────────────────────────────
    if overall_score >= 0.65:
        banner_color = (0, 0, 200)
        banner_bg    = (0, 0, 40)
    elif overall_score >= 0.35:
        banner_color = (0, 130, 230)
        banner_bg    = (0, 30, 50)
    else:
        banner_color = (0, 180, 80)
        banner_bg    = (0, 40, 10)

    banner_h = 38
    cv2.rectangle(out, (0, H - banner_h), (W, H), banner_bg, -1)
    cv2.rectangle(out, (0, H - banner_h), (W, H), banner_color, 2)

    banner_txt = f"Visual Forensics AI  |  {verdict}  |  Score: {overall_score*100:.1f}%  |  Regions: {len(suspicious_regions)}"
    bfont_scale = min(0.55, W / 900)
    (btw, bth), _ = cv2.getTextSize(banner_txt, cv2.FONT_HERSHEY_SIMPLEX, bfont_scale, 1)
    bx = max(10, (W - btw) // 2)
    cv2.putText(out, banner_txt,
                (bx, H - banner_h + bth + 8),
                cv2.FONT_HERSHEY_SIMPLEX, bfont_scale, banner_color, 1, cv2.LINE_AA)

    return out


def draw_copy_move_lines(
    image_bgr  : np.ndarray,
    match_pairs: List[Tuple],
    max_lines   : int = 40,
) -> np.ndarray:
    """
    Draw lines between copy-move match point pairs.

    Args:
        image_bgr  : Base BGR image.
        match_pairs: List of ((x1,y1),(x2,y2)) inlier pairs.
        max_lines  : Maximum number of lines to draw (to avoid clutter).

    Returns:
        Annotated BGR image.
    """
    out  = image_bgr.copy()
    step = max(1, len(match_pairs) // max_lines)
    for i, (pt1, pt2) in enumerate(match_pairs):
        if i % step != 0:
            continue
        p1 = (int(round(pt1[0])), int(round(pt1[1])))
        p2 = (int(round(pt2[0])), int(round(pt2[1])))
        cv2.line(out, p1, p2, COLOR_CYAN, 1, cv2.LINE_AA)
        cv2.circle(out, p1, 4, COLOR_GREEN,  -1)
        cv2.circle(out, p2, 4, COLOR_ORANGE, -1)
    return out


def draw_ocr_boxes(
    image_bgr : np.ndarray,
    detections: List[Dict],
    threshold  : float = 0.40,
) -> np.ndarray:
    """
    Draw OCR text bounding boxes, color-coded by anomaly score.

    Args:
        image_bgr : Base BGR image.
        detections: List of dicts from ocr_forensics.run_ocr_forensics().
        threshold : Anomaly threshold above which box is shown as suspicious.

    Returns:
        Annotated BGR image.
    """
    out = image_bgr.copy()
    for det in detections:
        pts     = np.array(det["box"], dtype=np.int32)
        anomaly = det.get("anomaly", 0.0)
        color   = COLOR_RED if anomaly >= threshold else COLOR_GREEN
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)

        # Small confidence label
        text  = f"{det.get('conf', 0):.2f}"
        x_min = int(pts[:, 0].min())
        y_min = int(pts[:, 1].min())
        cv2.putText(
            out, text, (x_min, max(y_min - 3, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
        )
    return out


def make_score_radar_chart(score_breakdown: Dict[str, float]) -> np.ndarray:
    """
    Generate a radar / spider chart of per-module anomaly scores.
    Returns an RGB image as numpy array.
    Compatible with matplotlib 3.8+ (uses buffer_rgba instead of tostring_argb).
    """
    labels  = ["OCR", "Copy-Move", "ELA", "Noise", "Deep-Learn"]
    keys    = ["ocr", "copy", "ela", "noise", "deep"]
    values  = [float(score_breakdown.get(k, 0)) for k in keys]
    values += values[:1]   # Close the polygon

    angles  = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    ax.plot(angles, values, color="#ff4b4b", linewidth=2)
    ax.fill(angles, values, color="#ff4b4b", alpha=0.30)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color="white", size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], color="#aaaaaa", size=7)
    ax.tick_params(colors="white")
    ax.spines["polar"].set_color("#444444")
    ax.grid(color="#333333")

    fig.tight_layout()
    fig.canvas.draw()

    # ── Fix: use buffer_rgba() for matplotlib 3.8+ compatibility ────────────
    try:
        # Preferred: buffer_rgba() available since matplotlib 3.3
        buf = fig.canvas.buffer_rgba()
        w_px, h_px = fig.canvas.get_width_height()
        img_rgba = np.frombuffer(buf, dtype=np.uint8).reshape((h_px, w_px, 4))
        # RGBA → RGB (drop alpha channel)
        img_rgb = img_rgba[:, :, :3]
    except AttributeError:
        # Final fallback: tostring_rgb (available in older matplotlib)
        try:
            buf = fig.canvas.tostring_rgb()
            w_px, h_px = fig.canvas.get_width_height()
            img_rgb = np.frombuffer(buf, dtype=np.uint8).reshape((h_px, w_px, 3))
        except Exception:
            # Last resort: return blank image
            img_rgb = np.zeros((400, 400, 3), dtype=np.uint8)
    finally:
        plt.close(fig)

    return img_rgb


def colorize_single_map(
    anomaly_map: np.ndarray,
    colormap   : int = cv2.COLORMAP_INFERNO,
) -> np.ndarray:
    """
    Convert a [0,1] float anomaly map to a colourized RGB image.

    Returns:
        RGB uint8 image.
    """
    heat_u8 = (np.clip(anomaly_map, 0, 1) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, colormap)
    return bgr_to_rgb(colored)
