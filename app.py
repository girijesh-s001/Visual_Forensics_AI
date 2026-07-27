"""
Visual Forensics AI - Multi-Layer Document Tampering Detection
==============================================================
Main Streamlit application.

Run with:
    streamlit run app.py
"""

import sys
import os
import io
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from modules.preprocessing    import preprocess_image
from modules.ocr_forensics    import run_ocr_forensics
from modules.copy_move        import run_copy_move
from modules.ela_analysis     import run_ela
from modules.noise_analysis   import run_noise_analysis
from modules.deep_tamper_model import run_deep_tamper
from modules.score_fusion     import fuse_scores, DEFAULT_WEIGHTS, DEFAULT_THRESHOLD
from modules.visualization    import (
    apply_heatmap_overlay,
    draw_suspicious_boxes,
    draw_copy_move_lines,
    draw_ocr_boxes,
    draw_forensic_highlight,
    colorize_single_map,
    make_score_radar_chart,
    bgr_to_rgb,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Visual Forensics AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Global ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .stApp {
    background: linear-gradient(135deg, #0a0c14 0%, #0f1117 50%, #0d1020 100%);
  }

  /* ── Hero banner ── */
  .hero {
    background: linear-gradient(135deg, #1a1f35 0%, #141824 100%);
    border: 1px solid #2a3150;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 30% 50%, rgba(99,102,241,0.12) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-title {
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 0.25rem 0;
  }
  .hero-sub {
    color: #8892a4; font-size: 0.95rem; margin: 0;
  }

  /* ── Metric cards ── */
  .metric-card {
    background: linear-gradient(135deg, #1a1f35, #161b2e);
    border: 1px solid #2a3150;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
  }
  .metric-card:hover { transform: translateY(-2px); border-color: #4a5180; }
  .metric-val {
    font-size: 2.2rem; font-weight: 700;
    background: linear-gradient(135deg, #f43f5e, #fb923c);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .metric-val.safe {
    background: linear-gradient(135deg, #34d399, #22d3ee);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .metric-label { color: #8892a4; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }

  /* ── Section headings ── */
  .section-title {
    font-size: 1.1rem; font-weight: 600; color: #c4cae0;
    border-left: 3px solid #6366f1;
    padding-left: 0.75rem;
    margin: 1.5rem 0 0.75rem;
  }

  /* ── Forensic highlight section ── */
  .forensic-highlight-banner {
    background: linear-gradient(135deg, #1a0a0a 0%, #200d0d 100%);
    border: 1px solid #5a1515;
    border-left: 5px solid #f43f5e;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin-bottom: 1rem;
  }
  .forensic-highlight-title {
    font-size: 1.15rem; font-weight: 700;
    color: #f87171;
    margin: 0 0 0.25rem 0;
  }
  .forensic-highlight-sub {
    color: #9ca3af; font-size: 0.85rem; margin: 0;
  }

  /* ── Finding cards ── */
  .finding-card {
    background: #141824;
    border: 1px solid #2a3150;
    border-left: 4px solid #f43f5e;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
  }
  .finding-card.safe { border-left-color: #34d399; }
  .finding-card.warn { border-left-color: #fb923c; }
  .finding-header { font-weight: 600; color: #e2e8f0; font-size: 0.95rem; margin-bottom: 0.3rem; }
  .finding-item   { color: #94a3b8; font-size: 0.85rem; margin: 0.15rem 0; }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] { background: #0d1020 !important; }

  /* ── Tab styling ── */
  .stTabs [data-baseweb="tab-list"] { background: #0f1117; border-radius: 8px; padding: 4px; gap: 4px; }
  .stTabs [data-baseweb="tab"] {
    background: transparent; color: #8892a4;
    border-radius: 6px; font-size: 0.85rem;
  }
  .stTabs [aria-selected="true"] { background: #1a1f35 !important; color: #c4cae0 !important; }

  /* ── Progress bar ── */
  .stProgress > div > div { background: linear-gradient(90deg, #6366f1, #8b5cf6); }

  /* ── Info / warning boxes ── */
  .disclaimer {
    background: rgba(251,146,60,0.08);
    border: 1px solid rgba(251,146,60,0.3);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    color: #fdba74;
    font-size: 0.82rem;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ── Helper: load image from upload ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def load_image(uploaded_file):
    """
    Convert a Streamlit UploadedFile → BGR numpy array.

    Returns None (instead of raising) if the file is missing, empty,
    or not a valid image, so the caller can show a friendly message
    instead of crashing with an unhandled traceback.
    """
    if uploaded_file is None:
        return None

    try:
        # UploadedFile is a BytesIO-like object. Reset its pointer first —
        # if anything upstream (widgets, reruns, caching) already read from
        # it, the cursor could be sitting at EOF, which yields an empty
        # image or a confusing error instead of the real one.
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        raw_bytes = uploaded_file.read() if hasattr(uploaded_file, "read") else uploaded_file
        if not raw_bytes:
            logger.warning("Uploaded file was empty.")
            return None

        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        arr_rgb = np.array(pil_img)
        return cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)

    except UnidentifiedImageError:
        logger.error("Uploaded file is not a valid/readable image.")
        return None
    except Exception as e:
        logger.error(f"Unexpected error while loading image: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ── Suspicion score → verdict ──────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def score_verdict(score: float):
    if score >= 0.65:
        return "HIGH SUSPICION", "high", "#f43f5e"
    elif score >= 0.35:
        return "MODERATE SUSPICION", "medium", "#fb923c"
    else:
        return "LOW SUSPICION", "low", "#34d399"


# ─────────────────────────────────────────────────────────────────────────────
# ── Sidebar: configuration ────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Configuration")
    st.markdown("---")

    st.markdown("### Fusion Weights")
    st.caption("These weights control how much each forensic layer influences the final score.")

    w_ocr   = st.slider(" OCR Consistency",   0.0, 1.0, DEFAULT_WEIGHTS["ocr"],   0.05)
    w_copy  = st.slider(" Copy-Move",          0.0, 1.0, DEFAULT_WEIGHTS["copy"],  0.05)
    w_ela   = st.slider(" Compression (ELA)", 0.0, 1.0, DEFAULT_WEIGHTS["ela"],   0.05)
    w_noise = st.slider(" Noise / Edges",      0.0, 1.0, DEFAULT_WEIGHTS["noise"], 0.05)
    w_deep  = st.slider(" Deep Learning",      0.0, 1.0, DEFAULT_WEIGHTS["deep"],  0.05)

    total_w = w_ocr + w_copy + w_ela + w_noise + w_deep
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"Weights sum to {total_w:.2f} (will be auto-normalized)")

    st.markdown("---")
    st.markdown("### Detection Threshold")
    threshold = st.slider(
        "Suspicion threshold",
        0.10, 0.90, DEFAULT_THRESHOLD, 0.05,
        help="Pixels above this value in the fused map are flagged as suspicious."
    )

    st.markdown("---")
    st.markdown("### Analysis Modules")
    enable_ocr   = st.checkbox("OCR Forensics",     value=True)
    enable_copy  = st.checkbox("Copy-Move Detection", value=True)
    enable_ela   = st.checkbox("ELA Analysis",       value=True)
    enable_noise = st.checkbox("Noise Analysis",     value=True)
    enable_deep  = st.checkbox("Deep Learning",      value=True)

    st.markdown("---")
    st.markdown(
        "<div style='color:#4a5180;font-size:0.75rem;'>"
        "Visual Forensics AI v1.1<br>Complete Edition"
        "</div>",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# ── Hero Banner ───────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">Visual Forensics AI</div>
  <p class="hero-sub">
    Multi-layer document tampering detection &amp; localization &nbsp;·&nbsp;
    OCR · Copy-Move · ELA · Noise · Deep Learning
  </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
   <strong>Forensic Disclaimer:</strong>
  All results are expressed as <em>potential forensic anomalies</em>.
  This system does not definitively prove that a document is authentic or forged.
  Results should be treated as investigative evidence requiring expert review.
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ── File upload ───────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a document image",
    type=["jpg", "jpeg", "png", "tiff", "tif", "bmp", "webp", "gif", "ico", "dib", "pgm", "ppm", "pnm"],
    help="Supported formats: JPG, JPEG, PNG, TIFF, BMP, WEBP, GIF and more. Best results on scanned documents, certificates, invoices, receipts.",
)

if uploaded is None:
    st.markdown("""
    <div style="
      background:#141824; border:2px dashed #2a3150; border-radius:12px;
      padding:3rem; text-align:center; color:#4a5180; margin-top:1rem;
    ">
      <div style="font-size:3rem;"></div>
      <div style="font-size:1.1rem; font-weight:500; color:#8892a4; margin:0.5rem 0;">
        Upload a document image to begin forensic analysis
      </div>
      <div style="font-size:0.85rem;">
        Supported: JPG · PNG · TIFF · BMP · WEBP · GIF · and all common image formats
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# ── Analysis Pipeline ────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
image_bgr = load_image(uploaded)

if image_bgr is None:
    st.error(
        "⚠️ Couldn't read that file as an image. "
        "Please make sure it's a valid, non-empty JPG or PNG and try uploading it again."
    )
    st.stop()

with st.spinner(" Running forensic analysis pipeline…"):
    t0 = time.time()

    # ── Progress tracker ─────────────────────────────────────────────────────
    prog_bar = st.progress(0, text="Preprocessing image…")

    # Step 1: Preprocessing — reduced to 640px for speed (O(n^2) improvement)
    preprocessed = preprocess_image(image_bgr, target_size=(640, 640))
    prog_bar.progress(12, text="Preprocessing complete ✓")

    H, W = preprocessed["gray"].shape

    # ── Disabled stubs (zero-cost placeholders) ───────────────────────────────
    def _stub_ocr():
        return {"anomaly_map": np.zeros((H, W), dtype=np.float32),
                "score": 0.0, "detections": [], "suspicious_boxes": [], "engine": "disabled"}
    def _stub_copy():
        return {"anomaly_map": np.zeros((H, W), dtype=np.float32),
                "score": 0.0, "match_pairs": [], "n_inliers": 0}
    def _stub_ela():
        return {"ela_raw": np.zeros((H, W), dtype=np.uint8),
                "anomaly_map": np.zeros((H, W), dtype=np.float32), "score": 0.0}
    def _stub_noise():
        return {"anomaly_map": np.zeros((H, W), dtype=np.float32),
                "laplacian_map": np.zeros((H, W), dtype=np.float32),
                "noise_map": np.zeros((H, W), dtype=np.float32),
                "edge_map": np.zeros((H, W), dtype=np.float32), "score": 0.0}
    def _stub_deep():
        return {"anomaly_map": np.zeros((H, W), dtype=np.float32),
                "score": 0.0, "method": "disabled"}

    _stubs = {"ocr": _stub_ocr, "copy": _stub_copy,
              "ela": _stub_ela, "noise": _stub_noise, "deep": _stub_deep}

    # ── Build callable tasks ──────────────────────────────────────────────────
    p = preprocessed   # closure capture
    tasks = {
        "ocr"  : (lambda: run_ocr_forensics(p))   if enable_ocr   else _stub_ocr,
        "copy" : (lambda: run_copy_move(p))        if enable_copy  else _stub_copy,
        "ela"  : (lambda: run_ela(p))              if enable_ela   else _stub_ela,
        "noise": (lambda: run_noise_analysis(p))   if enable_noise else _stub_noise,
        "deep" : (lambda: run_deep_tamper(p))      if enable_deep  else _stub_deep,
    }

    # ── Run all 5 modules in parallel ────────────────────────────────────────
    prog_bar.progress(18, text="Running all forensic modules in parallel…")
    results = {}
    with ThreadPoolExecutor(max_workers=5) as _pool:
        future_map = {_pool.submit(fn): name for name, fn in tasks.items()}
        done_count = 0
        for fut in as_completed(future_map):
            name = future_map[fut]
            try:
                results[name] = fut.result()
            except Exception as exc:
                logger.error(f"[{name}] failed: {exc}")
                results[name] = _stubs[name]()
            done_count += 1
            prog_bar.progress(18 + int(done_count * 15),
                              text=f"✓ {done_count}/5 modules complete")

    ocr_result   = results["ocr"]
    copy_result  = results["copy"]
    ela_result   = results["ela"]
    noise_result = results["noise"]
    deep_result  = results["deep"]

    # Step 7: Score fusion
    prog_bar.progress(94, text="Fusing forensic evidence…")
    raw_weights = {
        "ocr": w_ocr, "copy": w_copy, "ela": w_ela, "noise": w_noise, "deep": w_deep
    }
    # Auto-normalize weights
    wsum = sum(raw_weights.values())
    if wsum > 0:
        weights = {k: v / wsum for k, v in raw_weights.items()}
    else:
        weights = DEFAULT_WEIGHTS.copy()

    H, W = preprocessed["gray"].shape
    fusion = fuse_scores(
        ocr_result   = ocr_result,
        copy_result  = copy_result,
        ela_result   = ela_result,
        noise_result = noise_result,
        deep_result  = deep_result,
        image_shape  = (H, W),
        weights      = weights,
        threshold    = threshold,
    )
    elapsed = time.time() - t0
    prog_bar.progress(100, text=f" Analysis complete in {elapsed:.1f}s")

overall_score = fusion["overall_score"]
verdict, severity, verdict_color = score_verdict(overall_score)

# ─────────────────────────────────────────────────────────────────────────────
# ── Overall verdict banner ────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Forensic Verdict</div>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
metric_class = "safe" if severity == "low" else ""
with c1:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-val {metric_class}">{overall_score*100:.1f}%</div>
      <div class="metric-label">Overall Suspicion</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-val {metric_class}">{len(fusion['suspicious_regions'])}</div>
      <div class="metric-label">Suspicious Regions</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-val">{len(ocr_result['detections'])}</div>
      <div class="metric-label">Text Regions Detected</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-val">{copy_result['n_inliers']}</div>
      <div class="metric-label">Copy-Move Inliers</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    f"<div style='text-align:center; font-size:1.5rem; font-weight:700; color:{verdict_color};'>{verdict}</div>",
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────────────────────
# ── 🎯 FORENSIC CRIME REGION HIGHLIGHT  (primary feature) ────────────────────
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div class="forensic-highlight-banner">
  <div class="forensic-highlight-title">🎯 Forensic Crime Region Highlight</div>
  <div class="forensic-highlight-sub">
    Doubtable / suspicious regions marked directly on the original document image.
    Color coding: 🔴 High (≥65%) &nbsp; 🟠 Medium (40–65%) &nbsp; 🟡 Low (&lt;40%)
  </div>
</div>
""", unsafe_allow_html=True)

orig_rgb = bgr_to_rgb(preprocessed["original"])

if not fusion["suspicious_regions"]:
    # No suspicious regions — show clean image with green "CLEAR" banner
    clean_img = preprocessed["original"].copy()
    h_ci, w_ci = clean_img.shape[:2]
    cv2.rectangle(clean_img, (0, h_ci - 36), (w_ci, h_ci), (0, 30, 0), -1)
    cv2.rectangle(clean_img, (0, h_ci - 36), (w_ci, h_ci), (0, 180, 80), 2)
    txt = f"Visual Forensics AI  |  NO SUSPICIOUS REGIONS DETECTED  |  Score: {overall_score*100:.1f}%"
    tscale = min(0.5, w_ci / 1000)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, tscale, 1)
    cv2.putText(clean_img, txt, (max(6, (w_ci - tw)//2), h_ci - 36 + th + 6),
                cv2.FONT_HERSHEY_SIMPLEX, tscale, (0, 200, 100), 1, cv2.LINE_AA)

    col_l, col_r = st.columns(2)
    with col_l:
        st.image(orig_rgb, caption="Original document", use_container_width=True)
    with col_r:
        st.image(bgr_to_rgb(clean_img),
                 caption="✅ Forensic scan — No suspicious regions",
                 use_container_width=True)
    st.success(f"**No suspicious crime regions detected.** Overall suspicion score: **{overall_score*100:.1f}%**")
else:
    # Generate the annotated forensic highlight image
    forensic_highlighted = draw_forensic_highlight(
        preprocessed["original"],
        fusion["suspicious_regions"],
        fusion["final_map"],
        overall_score,
        verdict,
    )
    forensic_highlighted_rgb = bgr_to_rgb(forensic_highlighted)

    col_orig, col_highlight = st.columns(2)
    with col_orig:
        st.image(orig_rgb,
                 caption="Original document (unmodified)",
                 use_container_width=True)
    with col_highlight:
        st.image(forensic_highlighted_rgb,
                 caption=f"🔍 Forensic Crime Regions — {len(fusion['suspicious_regions'])} suspicious zone(s) detected",
                 use_container_width=True)

    # ── Quick region summary cards ────────────────────────────────────────────
    st.markdown("**Detected Suspicious Zones:**")
    region_cols = st.columns(min(len(fusion["suspicious_regions"]), 4))
    for idx, region in enumerate(fusion["suspicious_regions"][:4]):
        x, y, w, h = region["bbox"]
        rscore = region["score"]
        rcls   = "high" if rscore >= 0.65 else ("warn" if rscore >= 0.40 else "safe")
        rcolor = "#f43f5e" if rscore >= 0.65 else ("#fb923c" if rscore >= 0.40 else "#34d399")
        findings_brief = region["findings"][0] if region["findings"] else "Multi-layer anomaly"
        with region_cols[idx % 4]:
            st.markdown(f"""
<div class="finding-card {rcls}" style="text-align:center;">
  <div style="font-size:1.4rem;font-weight:700;color:{rcolor};">{rscore*100:.1f}%</div>
  <div class="finding-header">Region {idx+1}</div>
  <div class="finding-item">📍 ({x},{y}) — {w}×{h}px</div>
  <div class="finding-item" style="font-size:0.75rem;">{findings_brief[:50]}</div>
</div>""", unsafe_allow_html=True)

    if len(fusion["suspicious_regions"]) > 4:
        st.caption(f"+ {len(fusion['suspicious_regions']) - 4} more region(s) — see Full Report tab")


# ─────────────────────────────────────────────────────────────────────────────
# ── Main visualization tabs ────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Forensic Analysis Layers</div>", unsafe_allow_html=True)

tab_orig, tab_ocr, tab_copy, tab_ela, tab_noise, tab_deep, tab_final, tab_report = st.tabs([
    " Original",
    " OCR",
    " Copy-Move",
    " ELA",
    " Noise",
    " Deep Learning",
    " Final Map",
    " Report",
])

# ── Tab: Original ─────────────────────────────────────────────────────────────
with tab_orig:
    st.image(orig_rgb, caption="Original document (preprocessed / resized)", use_container_width=True)
    h_orig, w_orig = preprocessed["original"].shape[:2]
    st.caption(f"Resolution: {w_orig} × {h_orig} px")
    col_g, col_e = st.columns(2)
    with col_g:
        st.image(preprocessed["clahe"], caption="CLAHE contrast-enhanced grayscale",
                 use_container_width=True, clamp=True)
    with col_e:
        st.image(preprocessed["edges"], caption="Canny edge map",
                 use_container_width=True, clamp=True)

# ── Tab: OCR ──────────────────────────────────────────────────────────────────
with tab_ocr:
    st.markdown(f"**OCR Engine used:** {ocr_result['engine']}")
    st.markdown(f"**Text regions detected:** {len(ocr_result['detections'])}")
    st.markdown(f"**Anomaly score:** `{ocr_result['score']:.3f}`")

    col_a, col_b = st.columns(2)
    with col_a:
        ocr_overlay = draw_ocr_boxes(preprocessed["original"], ocr_result["detections"])
        st.image(bgr_to_rgb(ocr_overlay), caption="OCR text regions (red = suspicious, green = normal)",
                 use_container_width=True)
    with col_b:
        st.image(colorize_single_map(ocr_result["anomaly_map"], cv2.COLORMAP_HOT),
                 caption="OCR anomaly heatmap (bright = suspicious)", use_container_width=True)

    if ocr_result["detections"]:
        st.markdown("**Detected text regions (top 15 by anomaly):**")
        sorted_dets = sorted(ocr_result["detections"], key=lambda d: d.get("anomaly", 0), reverse=True)
        rows = []
        for det in sorted_dets[:15]:
            rows.append({
                "Text"   : det.get("text", ""),
                "OCR Confidence": f"{det.get('conf', 0):.2f}",
                "Anomaly Score" : f"{det.get('anomaly', 0):.3f}",
                "Status"        : "⚠️ Suspicious" if det.get("anomaly", 0) >= 0.40 else "✅ Normal",
            })
        st.table(rows)

# ── Tab: Copy-Move ────────────────────────────────────────────────────────────
with tab_copy:
    st.markdown(f"**RANSAC inliers:** {copy_result['n_inliers']}")
    st.markdown(f"**Copy-move score:** `{copy_result['score']:.3f}`")

    col_a, col_b = st.columns(2)
    with col_a:
        cm_img = draw_copy_move_lines(preprocessed["original"], copy_result["match_pairs"])
        st.image(bgr_to_rgb(cm_img), caption="Copy-move feature matches (cyan lines)",
                 use_container_width=True)
    with col_b:
        st.image(colorize_single_map(copy_result["anomaly_map"], cv2.COLORMAP_PLASMA),
                 caption="Copy-move suspicion mask", use_container_width=True)

    if copy_result["n_inliers"] >= 6:
        st.warning(f"**{copy_result['n_inliers']} geometrically consistent duplicate feature matches detected.** This is a potential indicator of copy-move manipulation.")
    else:
        st.success("No significant copy-move patterns detected.")

# ── Tab: ELA ──────────────────────────────────────────────────────────────────
with tab_ela:
    st.markdown(f"**ELA anomaly score:** `{ela_result['score']:.3f}`")
    st.markdown(
        "ELA amplifies differences between the original image and a re-compressed JPEG version. "
        "Regions with inconsistent compression history appear brighter."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(ela_result["ela_raw"], caption="Raw ELA map (amplified)", use_container_width=True)
    with col_b:
        ela_overlay = apply_heatmap_overlay(preprocessed["original"], ela_result["anomaly_map"],
                                            alpha=0.6, colormap=cv2.COLORMAP_INFERNO)
        st.image(bgr_to_rgb(ela_overlay), caption="ELA anomaly overlay", use_container_width=True)

# ── Tab: Noise ────────────────────────────────────────────────────────────────
with tab_noise:
    st.markdown(f"**Noise anomaly score:** `{noise_result['score']:.3f}`")
    st.markdown(
        "Local Laplacian variance (sharpness), noise residuals, and edge density "
        "are measured in sliding windows. Regions significantly different from the "
        "document average are flagged."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.image(colorize_single_map(noise_result["laplacian_map"]),
                 caption="Laplacian variance anomaly", use_container_width=True)
    with col_b:
        st.image(colorize_single_map(noise_result["noise_map"]),
                 caption="Noise residual anomaly", use_container_width=True)
    with col_c:
        st.image(colorize_single_map(noise_result["edge_map"]),
                 caption="Edge density anomaly", use_container_width=True)

    st.image(colorize_single_map(noise_result["anomaly_map"], cv2.COLORMAP_HOT),
             caption="Combined noise & edge inconsistency map", use_container_width=True)

# ── Tab: Deep Learning ────────────────────────────────────────────────────────
with tab_deep:
    method = deep_result.get("method", "unknown")
    st.markdown(f"**Method:** `{method}`")
    st.markdown(f"**Deep-learning score:** `{deep_result['score']:.3f}`")

    if method == "Supervised_TamperSegNet":
        st.markdown(
            "Supervised UNet-style TamperSegNet (ResNet18 backbone) was used. "
            "Pre-trained weights from `models/deep_tamper_model.pth` were loaded. "
            "The network outputs a per-pixel tamper probability map."
        )
    elif method == "ResNet34_PCA":
        st.markdown(
            "Pretrained ResNet34 (ImageNet) features are extracted from overlapping patches. "
            "PCA reconstruction error identifies patches that deviate from the document's "
            "typical feature distribution — a proxy for tampered regions."
        )
    else:
        st.markdown(
            "DFT fallback was used (PyTorch or scikit-learn not available). "
            "High-frequency magnitude anomalies are shown."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(colorize_single_map(deep_result["anomaly_map"], cv2.COLORMAP_VIRIDIS),
                 caption="Deep-learning anomaly map", use_container_width=True)
    with col_b:
        dl_overlay = apply_heatmap_overlay(preprocessed["original"], deep_result["anomaly_map"],
                                           alpha=0.55, colormap=cv2.COLORMAP_VIRIDIS)
        st.image(bgr_to_rgb(dl_overlay), caption="Deep-learning overlay", use_container_width=True)

# ── Tab: Final Map ────────────────────────────────────────────────────────────
with tab_final:
    st.markdown(f"**Fusion threshold:** `{threshold}`")
    st.markdown(f"**Overall suspicion score:** `{overall_score:.3f}` → {verdict}")

    # Score radar chart
    try:
        radar_img = make_score_radar_chart(fusion["score_breakdown"])
        col_r, col_m = st.columns([1, 2])
        with col_r:
            st.image(radar_img, caption="Per-module anomaly scores", use_container_width=True)
        with col_m:
            # Per-module score bars
            st.markdown("**Per-module contribution:**")
            module_names = {
                "ocr": "🔤 OCR Forensics",
                "copy": "📋 Copy-Move",
                "ela": "🗜️ ELA",
                "noise": "📡 Noise Analysis",
                "deep": "🧠 Deep Learning",
            }
            for k, name in module_names.items():
                s = fusion["score_breakdown"].get(k, 0)
                w = fusion["weights"].get(k, 0)
                st.markdown(f"`{name}` — Score: **{s:.3f}** | Weight: **{w:.2f}**")
                st.progress(float(s))
    except Exception as e:
        st.warning(f"Radar chart unavailable: {e}")

    # Final heatmap overlay
    final_overlay = apply_heatmap_overlay(
        preprocessed["original"], fusion["final_map"],
        alpha=0.55, colormap=cv2.COLORMAP_JET
    )
    final_boxes = draw_suspicious_boxes(final_overlay, fusion["suspicious_regions"])
    st.image(bgr_to_rgb(final_boxes),
             caption="Final fused forensic heatmap with suspicious region bounding boxes",
             use_container_width=True)

    # Binary mask
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.image(colorize_single_map(fusion["final_map"], cv2.COLORMAP_JET),
                 caption="Fused anomaly map", use_container_width=True)
    with col_m2:
        st.image(fusion["binary_mask"],
                 caption=f"Binary suspicion mask (threshold={threshold})",
                 use_container_width=True, clamp=True)

# ── Tab: Report ───────────────────────────────────────────────────────────────
with tab_report:
    st.markdown(f"""
## 📋 Forensic Report

| Field | Value |
|---|---|
| **File name** | `{uploaded.name}` |
| **Overall suspicion score** | **{overall_score*100:.1f}%** |
| **Verdict** | {verdict} |
| **Suspicious regions detected** | {len(fusion['suspicious_regions'])} |
| **OCR text regions** | {len(ocr_result['detections'])} |
| **Copy-move RANSAC inliers** | {copy_result['n_inliers']} |
| **OCR engine** | {ocr_result['engine']} |
| **Deep-learning method** | {deep_result.get('method', 'N/A')} |
| **Analysis time** | {elapsed:.1f} seconds |

---

### Per-Module Anomaly Scores

| Module | Score | Weight |
|---|---|---|
| 🔤 OCR Forensics | {fusion['score_breakdown']['ocr']:.3f} | {fusion['weights']['ocr']:.2f} |
| 📋 Copy-Move Detection | {fusion['score_breakdown']['copy']:.3f} | {fusion['weights']['copy']:.2f} |
| 🗜️ ELA (Compression) | {fusion['score_breakdown']['ela']:.3f} | {fusion['weights']['ela']:.2f} |
| 📡 Noise Analysis | {fusion['score_breakdown']['noise']:.3f} | {fusion['weights']['noise']:.2f} |
| 🧠 Deep Learning | {fusion['score_breakdown']['deep']:.3f} | {fusion['weights']['deep']:.2f} |

---

### Suspicious Region Details
""")

    if not fusion["suspicious_regions"]:
        st.markdown("""
<div class="finding-card safe">
  <div class="finding-header">✅ No suspicious regions detected</div>
  <div class="finding-item">No regions exceeded the configured suspicion threshold across all forensic layers.</div>
</div>
""", unsafe_allow_html=True)
    else:
        for i, region in enumerate(fusion["suspicious_regions"]):
            x, y, w, h   = region["bbox"]
            r_score       = region["score"]
            findings      = region["findings"]
            card_class    = "high" if r_score >= 0.65 else ("warn" if r_score >= 0.40 else "safe")

            findings_html = "".join(f"<div class='finding-item'>• {f}</div>" for f in findings)
            st.markdown(f"""
<div class="finding-card {card_class}">
  <div class="finding-header">
    Region {i+1} — Suspicion score: {r_score*100:.1f}%
    &nbsp; | &nbsp; Location: ({x}, {y}) &nbsp; Size: {w}×{h} px
  </div>
  {findings_html}
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
### ⚠️ Forensic Disclaimer

All findings in this report are expressed as **potential forensic anomalies**.
Terms such as *"suspicious," "potentially manipulated,"* and *"forensic anomaly"*
indicate elevated statistical deviation from expected document patterns,
not conclusive proof of forgery.

Results must be interpreted by a qualified forensic expert in the context of:
- The document's known history and origin
- Comparable authentic documents
- Additional investigative evidence

This system is an investigative aid and **does not constitute legal evidence**.
""")

    # Download report as text
    report_txt = f"""VISUAL FORENSICS AI - FORENSIC REPORT
{'='*50}
File: {uploaded.name}
Overall Suspicion Score: {overall_score*100:.1f}%
Verdict: {verdict}
Suspicious Regions: {len(fusion['suspicious_regions'])}
Analysis Time: {elapsed:.1f}s

PER-MODULE SCORES
{'─'*40}
OCR Forensics:    {fusion['score_breakdown']['ocr']:.3f}
Copy-Move:        {fusion['score_breakdown']['copy']:.3f}
ELA:              {fusion['score_breakdown']['ela']:.3f}
Noise Analysis:   {fusion['score_breakdown']['noise']:.3f}
Deep Learning:    {fusion['score_breakdown']['deep']:.3f}

SUSPICIOUS REGIONS
{'─'*40}
"""
    for i, region in enumerate(fusion["suspicious_regions"]):
        x, y, w, h = region["bbox"]
        report_txt += f"\nRegion {i+1}: score={region['score']*100:.1f}% at ({x},{y}) size {w}x{h}px\n"
        for f in region["findings"]:
            report_txt += f"  • {f}\n"

    report_txt += f"\n{'='*50}\nDISCLAIMER: Forensic evidence only. Not conclusive proof.\n"

    st.download_button(
        "⬇️ Download Forensic Report (.txt)",
        data=report_txt,
        file_name=f"forensic_report_{uploaded.name.split('.')[0]}.txt",
        mime="text/plain",
    )