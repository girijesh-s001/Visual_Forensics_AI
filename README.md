# Visual Forensics AI

**Multi-Layer Document Tampering Detection & Localization**

An AI-powered visual forensics system that analyzes uploaded document images and determines whether they contain potentially manipulated regions. The system combines **5 independent forensic layers** whose evidence is fused to localize suspicious regions and produce an explainable forensic report.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on OCR:** PaddleOCR is the primary OCR engine. EasyOCR is used as a fallback.  
> If PaddleOCR installation fails on your platform, the system will automatically switch to EasyOCR.

### 2. Run the application

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Project Structure

```
visual-forensics-ai/
│
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── README.md
│
└── modules/
    ├── __init__.py
    ├── preprocessing.py        # Image preprocessing pipeline
    ├── ocr_forensics.py        # OCR-based text consistency analysis
    ├── copy_move.py            # Copy-move forgery detection (ORB + RANSAC)
    ├── ela_analysis.py         # Error Level Analysis (JPEG compression)
    ├── noise_analysis.py       # Noise & edge inconsistency analysis
    ├── deep_tamper_model.py    # Deep learning tamper localization
    ├── score_fusion.py         # Multi-layer score fusion
    └── visualization.py        # Heatmaps, overlays, bounding boxes
```

---

## Forensic Modules

### 1. Image Preprocessing (`preprocessing.py`)
- **Purpose:** Create standardized representations for all forensic modules.
- **Methods:** Resize (aspect-ratio preserving), grayscale conversion, bilateral filter denoising, CLAHE contrast enhancement, Canny edge detection.
- **Formula:** `Gray = 0.299R + 0.587G + 0.114B`

### 2. OCR Forensics (`ocr_forensics.py`)
- **Purpose:** Detect inconsistencies in text appearance that may indicate edited content.
- **Engine:** PaddleOCR (primary) → EasyOCR (fallback)
- **Metrics:** Bounding-box height deviation, OCR confidence penalty, color deviation from median.
- **Formula:** `Anomaly = w_h * height_dev + w_c * confidence_penalty + w_col * color_dev`

### 3. Copy-Move Detection (`copy_move.py`)
- **Purpose:** Find duplicate regions pasted within the same document.
- **Method:** ORB keypoint detection → BFMatcher (Hamming distance) → spatial filter → RANSAC homography verification.
- **Formula:** `Hamming Distance D(x,y) = popcount(x XOR y)`

### 4. ELA — Error Level Analysis (`ela_analysis.py`)
- **Purpose:** Detect regions with inconsistent JPEG compression history.
- **Method:** Re-save at fixed quality (90), compute amplified absolute difference.
- **Formula:** `ELA(x,y) = |I_original(x,y) - I_recompressed(x,y)|`

### 5. Noise & Edge Analysis (`noise_analysis.py`)
- **Purpose:** Flag regions with abnormally different sharpness, blur, or noise patterns.
- **Method:** Sliding-window Laplacian variance, noise residual variance, Canny edge density; z-score anomaly detection.
- **Formula:** `Laplacian Variance = Var(∇²I)`

### 6. Deep Learning Tamper Localization (`deep_tamper_model.py`)
- **Purpose:** Detect visually anomalous patches using pretrained deep features.
- **Method:** Pretrained ResNet34 (ImageNet) encoder → patch feature extraction → PCA reconstruction error anomaly map.
- **Fallback:** DFT frequency anomaly if PyTorch/sklearn unavailable.

### 7. Score Fusion (`score_fusion.py`)
- **Purpose:** Combine all forensic maps into a unified decision.
- **Formula:** `Final_Score = w1*S_ocr + w2*S_copy + w3*S_ela + w4*S_noise + w5*S_deep`
- **Post-processing:** Morphological open/close → connected components → region descriptions.

---

## Configuration

All parameters are adjustable via the **Streamlit sidebar**:

| Parameter | Default | Description |
|---|---|---|
| OCR weight | 0.20 | Influence of OCR anomalies on final score |
| Copy-Move weight | 0.20 | Influence of copy-move detection |
| ELA weight | 0.10 | Influence of compression artifact analysis |
| Noise weight | 0.10 | Influence of noise/edge inconsistency |
| Deep Learning weight | 0.40 | Influence of deep feature anomaly |
| Threshold | 0.40 | Binary mask threshold for suspicious regions |

Individual modules can be **enabled/disabled** independently.

---

## Output

The application provides:

1. **Original document** with preprocessing views (CLAHE, edges)
2. **OCR analysis** — text boxes color-coded by anomaly score + table
3. **Copy-move map** — feature match lines + suspicion mask
4. **ELA heatmap** — compression artifact visualization
5. **Noise maps** — Laplacian, noise residual, edge density
6. **Deep learning map** — ResNet34 PCA reconstruction error
7. **Final fused heatmap** — weighted combination with bounding boxes
8. **Forensic report** — per-region findings + downloadable .txt report

---

## Forensic Disclaimer

All results are expressed as **potential forensic anomalies**. This system does not definitively prove that a document is authentic or forged. Results should be treated as investigative evidence requiring review by a qualified forensic expert.

Terms like *"suspicious," "potentially manipulated,"* and *"forensic anomaly"* indicate statistical deviation from expected document patterns, **not conclusive proof of forgery**.

---

## Technology Stack

| Component | Library |
|---|---|
| Web Interface | Streamlit |
| Computer Vision | OpenCV, NumPy |
| OCR (primary) | PaddleOCR |
| OCR (fallback) | EasyOCR |
| Deep Learning | PyTorch + torchvision (ResNet34) |
| Dimensionality Reduction | scikit-learn PCA |
| Image I/O | Pillow |
| Visualization | Matplotlib |

OUTPUT IMAGES :
--------------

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


