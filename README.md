# Visual Forensics AI

**Multi-Layer Document Tampering Detection & Localization**

Visual Forensics AI is an automated document forensics analysis suite designed to detect and localize digital tampering in documents, receipts, IDs, certificates, and contracts. Rather than relying on a single detection heuristic, the system combines classical computer vision, signal processing, text metadata analysis, and deep neural feature representations into a unified, explainable score fusion pipeline.

---

## Key Features & Capabilities

- **Multi-Layer Analysis**: Runs 5 independent forensic checks concurrently (OCR Consistency, Copy-Move, ELA, Noise/Edge Analysis, and Deep Learning Anomaly Detection).
- **Pixel-Level Localization**: Identifies exact bounding boxes and pixel regions associated with potential modifications.
- **Explainable Forensic Reports**: Generates automated narrative explanations and structural risk assessments (Low, Medium, High, Critical) with downloadable audit logs.
- **Interactive UI**: Built with Streamlit, enabling adjustable weights, threshold tuning, and interactive multi-layer inspection.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note on OCR Support:** PaddleOCR is configured as the primary text recognition engine. If PaddleOCR is not installed or encounters platform issues, the system automatically falls back to EasyOCR.

### 2. Run the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser to access the dashboard.

---

## Project Architecture

```
visual-forensics-ai/
├── app.py                      # Interactive Streamlit dashboard & workflow controller
├── train_deep_model.py         # PyTorch training pipeline for tamper segmentation
├── requirements.txt            # Project dependencies
├── README.md                   # Documentation & technical guide
└── modules/
    ├── __init__.py
    ├── preprocessing.py        # Normalization, CLAHE, bilateral filtering, edge detection
    ├── ocr_forensics.py        # OCR text geometry, font size, and color consistency
    ├── copy_move.py            # Keypoint matching (ORB + RANSAC homography)
    ├── ela_analysis.py         # Error Level Analysis (JPEG compression artifact delta)
    ├── noise_analysis.py       # High-pass noise residuals & Laplacian blur variances
    ├── deep_tamper_model.py    # ResNet34 deep feature extraction & PCA reconstruction
    ├── score_fusion.py         # Dynamic multi-layer fusion, morphology & localization
    └── visualization.py        # Color maps, overlays, radar plots, and side-by-side views
```

---

## The End-to-End Pipeline

```
                       [ Input Document Image ]
                                  │
                                  ▼
                   [ 1. Image Preprocessing Pipeline ]
          (Dimension Standardization, Bilateral Filter, CLAHE, Edges)
                                  │
      ┌───────────────────────────┼───────────────────────────┐
      │                           │                           │
      ▼                           ▼                           ▼
[ 2. OCR Forensics ]    [ 3. Copy-Move Check ]      [ 4. ELA Analysis ]
 (Font/Color/Height)       (ORB + RANSAC)          (JPEG Compression Δ)
      │                           │                           │
      └───────────────────────────┼───────────────────────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
       [ 5. Noise/Edge Analysis ]      [ 6. Deep Anomaly Model ]
        (Laplacian & Residuals)          (ResNet34 + PCA Error)
                 │                                 │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                     [ 7. Multi-Layer Score Fusion ]
           (Normalized Weighted Aggregation + Morphological Clean)
                                  │
                                  ▼
               [ 8. Bounding Box & Risk Localization ]
          (Connected Components Analysis + Forensic Report Engine)
                                  │
                                  ▼
                     [ Interactive Visual UI & PDF ]
```

1. **Preprocessing**: The input image is resized with an aspect-ratio-preserving transformation and passed through bilateral denoising and CLAHE contrast enhancement.
2. **Parallel Forensic Extraction**: The document is analyzed independently by 5 distinct forensic engines, producing normalized 2D anomaly probability heatmaps in the range $[0.0, 1.0]$.
3. **Score Fusion**: Heatmaps are combined using active layer weighting, followed by binary thresholding and morphological closing/opening to remove spurious pixel noise.
4. **Localization & Reasoning**: Connected component analysis groups suspicious pixels into bounding boxes, computes area and confidence metrics, and writes an explainable summary report.

---

## Detailed Forensic Modules & Model Choices

### 1. Preprocessing (`preprocessing.py`)
- **Bilateral Filtering**: Unlike standard Gaussian smoothing, bilateral filtering smooths flat regions while strictly preserving sharp text edges by considering both spatial distance and radiometric (color) intensity differences.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Enhances local contrast across small contextual tiles ($8 \times 8$), preventing over-amplification of noise while revealing faint background alterations or erased text stamps.

### 2. OCR Consistency Forensics (`ocr_forensics.py`)
- **How it works**: Extracts recognized text tokens, bounding box coordinates, and recognition confidence. It evaluates standard deviation in text height, median color distance in RGB space, and per-word OCR confidence drops.
- **Why it matters**: When text is spliced or edited using standard PDF editors or photo tools, the forged characters frequently exhibit minor variations in font rendering, baseline alignment, or antialiasing color tone.

### 3. Copy-Move Forgery Detection (`copy_move.py`)
- **How it works**: Uses **ORB (Oriented FAST and Rotated BRIEF)** to detect interest points and compute 256-bit binary descriptors. Matches are filtered using **Hamming Distance**, spatial Euclidean distance pruning (to prevent self-matching within adjacent pixels), and **RANSAC (Random Sample Consensus)** homography estimation.
- **Why ORB + RANSAC**: ORB is computationally efficient, rotation-invariant, and patent-free compared to SIFT/SURF. RANSAC fits a valid geometric projective transformation ($H$) between matched clusters, filtering out random false-positive matches and keeping true duplicated text or stamp regions.

### 4. Error Level Analysis / ELA (`ela_analysis.py`)
- **How it works**: The image is re-saved at a known JPEG compression quality factor ($Q = 90$). The absolute difference between the original and recompressed pixel values is computed and amplified:
  $$\text{ELA}(x, y) = |\mathbf{I}_{\text{original}}(x, y) - \mathbf{I}_{\text{recompressed}}(x, y)| \times \text{scale}$$
- **Why it matters**: In authentic single-compression JPEG files, the entire image error levels approach uniform distribution. If a portion of another image is spliced into a document and saved, the spliced section has undergone a different compression history, appearing as bright high-error anomalies in the ELA map.

### 5. Noise & Edge Inconsistency Analysis (`noise_analysis.py`)
- **Laplacian Variance**: Computes the second-order spatial derivative ($\nabla^2 I$) across sliding windows ($32 \times 32$). Spliced regions often exhibit mismatched optical sharpness or synthetic blur.
- **High-Pass Noise Residuals**: Extracted by subtracting a median/Gaussian filtered version from the image. Authentic camera/scanner sensors introduce uniform Poisson-Gaussian sensor noise (PRNU artifacts). Spliced digital elements disrupt this noise floor, detected via sliding window variance $Z$-score anomalies.

### 6. Deep Learning Tamper Localization (`deep_tamper_model.py`)
- **Why ResNet-34 Feature Extraction + PCA**: Document tampering datasets are diverse, and supervised models trained on narrow datasets can overfit to specific artifacts. Using a deep **ResNet-34** backbone pretrained on ImageNet yields rich semantic and texture representations from mid-level convolutional layers (`layer2` / `layer3`).
- **PCA Reconstruction Error**: Feature vectors are extracted across regular spatial grids. Standard background regions form a low-dimensional subspace under Principal Component Analysis (PCA). Manipulated or pasted regions fail to reconstruct accurately, yielding high squared reconstruction error:
  $$\text{Error}(x) = \|\mathbf{f}(x) - \mathbf{W}\mathbf{W}^T \mathbf{f}(x)\|^2$$
- **U-Net Segmentation Option (`train_deep_model.py`)**: For environments with annotated document tampering masks, a full U-Net architecture with a ResNet-34 encoder is provided for supervised end-to-end pixel-level segmentation.

### 7. Multi-Layer Score Fusion (`score_fusion.py`)
- **Dynamic Normalization**: Each layer's anomaly map is independently scaled ($[0, 1]$) and weighted:
  $$S_{\text{fused}}(x, y) = \frac{\sum_{i=1}^{N} w_i \cdot M_i(x, y)}{\sum_{i=1}^{N} w_i}$$
- **Morphological Refinement**: A morphological opening removes single-pixel salt noise, followed by closing to bridge coherent tampered clusters. Connected components analysis extracts precise bounding boxes, surface area coverage, and per-region tamper confidence.

---

## Technical Glossary

| Term | Meaning & Forensic Role |
|---|---|
| **ELA (Error Level Analysis)** | Technique analyzing JPEG compression error differentials across an image to find spliced regions. |
| **Bilateral Filter** | An edge-preserving smoothing filter that reduces noise without blurring critical structural text edges. |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalization; exposes subtle localized edits and erased text. |
| **ORB** | Oriented FAST and Rotated BRIEF; fast, rotation-invariant keypoint detection and binary descriptor method. |
| **Hamming Distance** | Number of bit positions in which two binary vectors differ; used for ultra-fast descriptor matching in ORB. |
| **RANSAC** | Iterative algorithm estimating mathematical model parameters (homography) while rejecting statistical outliers. |
| **Laplacian Variance** | Metric measuring edge sharpness ($\text{Var}(\nabla^2 I)$); flags blur inconsistencies from spliced content. |
| **Noise Residual** | High-frequency signal remaining after subtracting low-pass structural components; reveals sensor noise mismatches. |
| **PCA Reconstruction Error**| Measure of how poorly a feature patch is represented by the dominant principal components of the document. |
| **Connected Components** | Graph labeling technique that groups adjacent positive binary pixels into discrete suspicious regions. |

---

## Configuration & Tuning

All module weights and detection thresholds can be adjusted via the Streamlit sidebar:

| Parameter | Default | Range | Description |
|---|---|---|---|
| **Deep Learning Weight** | `0.40` | `0.0 - 1.0` | Weight of deep feature PCA anomaly map |
| **OCR Consistency Weight** | `0.20` | `0.0 - 1.0` | Weight of font/color/size text anomaly scores |
| **Copy-Move Weight** | `0.20` | `0.0 - 1.0` | Weight of ORB + RANSAC duplicate patch detector |
| **ELA Weight** | `0.10` | `0.0 - 1.0` | Weight of JPEG recompression error differences |
| **Noise Inconsistency Weight** | `0.10` | `0.0 - 1.0` | Weight of noise residual and blur variations |
| **Suspicion Threshold** | `0.40` | `0.0 - 1.0` | Cutoff value for converting fused heatmap to binary masks |

---

## Output Visualizations

The tool generates:
1. **Interactive Overlay**: Document image overlaid with a heat colormap (Jet / Turbo) and localized bounding boxes.
2. **Layer Inspection Tabs**: Individual inspection of CLAHE, Edges, ELA, Copy-Move matches, Noise Residuals, and Deep Features.
3. **Radar Summary Chart**: Multi-axis radar diagram displaying threat vectors across all 5 forensic layers.
4. **Forensic Audit Report**: Structured breakdown of detected regions, risk classifications, and downloadable audit text log.

---

## Forensic Disclaimer

Results produced by Visual Forensics AI represent **probabilistic anomaly detections** and statistical indicators of potential digital tampering. The outputs are intended for investigative triage, auditing, and pre-screening. They do not constitute conclusive legal proof of document authenticity or forgery without review by a certified digital forensics expert.

---

## Output Images

<img width="1919" height="899" alt="image" src="https://github.com/user-attachments/assets/909cff7e-192d-48d5-9e61-49f1db73cc07" />
<img width="1919" height="791" alt="image" src="https://github.com/user-attachments/assets/dee4bb40-2751-4f73-a844-abd2ef22e467" />
<img width="1426" height="305" alt="image" src="https://github.com/user-attachments/assets/9da2da32-b9e2-4b93-afd2-fe74455b026e" />
<img width="1440" height="746" alt="image" src="https://github.com/user-attachments/assets/4b29748b-71c3-4d5d-a521-2d3d05d30317" />
<img width="1337" height="880" alt="image" src="https://github.com/user-attachments/assets/ff3cf6e2-a768-4df7-8490-7bf434c14b89" />
<img width="1338" height="480" alt="image" src="https://github.com/user-attachments/assets/addccea5-b6cd-4973-8337-d4bcfd18aaf0" />
<img width="1344" height="482" alt="image" src="https://github.com/user-attachments/assets/031b6baa-c426-450d-b93b-a36a2ae9868d" />
<img width="1343" height="899" alt="image" src="https://github.com/user-attachments/assets/a9e45a8f-5c3a-45cf-8718-f82cc0afb344" />
<img width="1343" height="589" alt="image" src="https://github.com/user-attachments/assets/310c1df9-a49f-4425-9b41-20317c224ef7" />
<img width="1351" height="534" alt="image" src="https://github.com/user-attachments/assets/54f44b84-ba0d-4c48-a0ba-d38aaf88b9b7" />
