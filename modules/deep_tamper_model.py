"""
Module: deep_tamper_model.py
Purpose: Deep-learning-based tamper localization using a pretrained ResNet encoder
         as a feature extractor with anomaly detection via PCA reconstruction error.

Algorithm:
  Since a fully supervised document-forgery segmentation dataset is not available
  during a 24-hour hackathon, we use a self-supervised approach:

  1. Load a pretrained ResNet34 (ImageNet weights) as a frozen feature extractor.
  2. Extract multi-scale feature maps from the intermediate layers for a grid of
     overlapping patches.
  3. Fit a PCA model on the patch feature vectors of the uploaded document
     (representing the document's "normal" feature distribution).
  4. Compute the PCA reconstruction error for each patch.  Patches with high
     reconstruction error deviate from the document's average appearance and are
     flagged as potentially manipulated.
  5. Upsample the per-patch error map to full resolution.

Mathematics:
  Feature vector:   f_i = Encoder(patch_i)  ∈ R^d
  PCA reconstruct:  f̂_i = V_k V_k^T (f_i - μ)  +  μ
  Reconstruction error: e_i = || f_i - f̂_i ||₂
  Anomaly map: Upsample(normalize(e))

Note:
  This module requires torch and torchvision.
  GPU is used if available; CPU fallback is always provided.
"""

import numpy as np
import cv2
import logging
import os
from typing import Dict, Any

logger = logging.getLogger(__name__)

# ── Model Definition ──────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models

    class TamperSegNet(nn.Module):
        """
        UNet-style tamper segmentation network backed by a ResNet18 encoder.
        Skip connections use F.interpolate to handle any spatial size safely.
        """
        def __init__(self):
            super().__init__()
            try:
                try:
                    self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                except Exception:
                    self.backbone = models.resnet18(pretrained=True)
            except Exception:
                self.backbone = models.resnet18(pretrained=False)

            self.layer0 = nn.Sequential(
                self.backbone.conv1,
                self.backbone.bn1,
                self.backbone.relu,
                self.backbone.maxpool
            )
            self.layer1 = self.backbone.layer1   # out: 64  ch
            self.layer2 = self.backbone.layer2   # out: 128 ch
            self.layer3 = self.backbone.layer3   # out: 256 ch
            self.layer4 = self.backbone.layer4   # out: 512 ch

            self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
            self.conv1 = nn.Sequential(
                nn.Conv2d(512, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU()
            )
            self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
            self.conv2 = nn.Sequential(
                nn.Conv2d(256, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU()
            )
            self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.conv3 = nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU()
            )
            self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.conv4 = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU()
            )
            self.up_final = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
            self.final_conv = nn.Conv2d(16, 1, kernel_size=1)

        def _match_size(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            """Interpolate x to match the spatial size of target if needed."""
            if x.shape[2:] != target.shape[2:]:
                x = F.interpolate(x, size=target.shape[2:],
                                  mode="bilinear", align_corners=False)
            return x

        def forward(self, x):
            x0 = self.layer0(x)
            x1 = self.layer1(x0)
            x2 = self.layer2(x1)
            x3 = self.layer3(x2)
            x4 = self.layer4(x3)

            d1 = self.up1(x4)
            d1 = self._match_size(d1, x3)        # ← size-safe skip
            d1 = torch.cat([d1, x3], dim=1)
            d1 = self.conv1(d1)

            d2 = self.up2(d1)
            d2 = self._match_size(d2, x2)        # ← size-safe skip
            d2 = torch.cat([d2, x2], dim=1)
            d2 = self.conv2(d2)

            d3 = self.up3(d2)
            d3 = self._match_size(d3, x1)        # ← size-safe skip
            d3 = torch.cat([d3, x1], dim=1)
            d3 = self.conv3(d3)

            d4 = self.up4(d3)
            d4 = self.conv4(d4)

            d5 = self.up_final(d4)
            out = self.final_conv(d5)
            return torch.sigmoid(out)

except ImportError:
    class TamperSegNet:
        pass


# ── Configuration ─────────────────────────────────────────────────────────────
PATCH_SIZE    = 64     # Patch size in pixels
PATCH_STRIDE  = 48    # Stride between patches — increased for speed
PCA_COMPONENTS = 16    # Number of PCA components to keep (information bottleneck)
RESIZE_INPUT  = 112    # Smaller resize for speed (was 224)
BATCH_SIZE    = 64     # Larger batch for faster throughput

# ── Singleton encoder cache (loaded once per process) ────────────────────────
_ENCODER_CACHE = None


def _build_encoder():
    """
    Load pretrained ResNet34 from torchvision and wrap it to return
    feature vectors (pooled output of layer3 + layer4).
    Uses a module-level singleton so weights are loaded only once.
    """
    global _ENCODER_CACHE
    if _ENCODER_CACHE is not None:
        return _ENCODER_CACHE

    import torch
    import torch.nn as nn
    import torchvision.models as models

    class ResNet34Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            # Use layers up to layer3 (stride-16 feature map)
            self.stem   = nn.Sequential(backbone.conv1, backbone.bn1,
                                        backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.pool   = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.pool(x)
            return x.view(x.size(0), -1)  # (B, 256)

    model = ResNet34Encoder()
    model.eval()
    _ENCODER_CACHE = model
    return model


def _extract_patches(image_bgr: np.ndarray, patch_size: int, stride: int):
    """
    Extract overlapping patches from image.
    Returns:
      patches: list of (patch_array, cy, cx)  where cy,cx are patch centres
    """
    H, W    = image_bgr.shape[:2]
    patches = []
    ys = list(range(0, H - patch_size + 1, stride)) + [max(0, H - patch_size)]
    xs = list(range(0, W - patch_size + 1, stride)) + [max(0, W - patch_size)]
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            p  = image_bgr[y:y+patch_size, x:x+patch_size]
            cy = y + patch_size // 2
            cx = x + patch_size // 2
            patches.append((p, cy, cx))
    return patches


def _patches_to_tensor(patches_bgr, resize_to: int):
    """Convert a list of BGR patches to a normalised torch tensor."""
    import torch
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((resize_to, resize_to)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])
    tensors = []
    for p in patches_bgr:
        rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB)
        tensors.append(tf(rgb))
    return torch.stack(tensors)   # (N, 3, resize_to, resize_to)


def _pca_anomaly(features: np.ndarray, n_components: int) -> np.ndarray:
    """
    Fit PCA on the feature matrix and return per-sample reconstruction error.
    features: (N, d)
    Returns: (N,) reconstruction error array
    """
    from sklearn.decomposition import PCA
    n_comp = min(n_components, features.shape[0] - 1, features.shape[1])
    if n_comp < 1:
        return np.zeros(features.shape[0])
    pca    = PCA(n_components=n_comp, svd_solver="randomized")
    proj   = pca.fit_transform(features)             # (N, n_comp)
    recon  = pca.inverse_transform(proj)             # (N, d)
    errors = np.linalg.norm(features - recon, axis=1)  # (N,)
    return errors


def _fallback_anomaly_map(preprocessed: Dict) -> Dict[str, Any]:
    """Simple frequency-based fallback when torch / sklearn are unavailable."""
    gray       = preprocessed["gray"]
    H, W       = gray.shape[:2]
    dft        = cv2.dft(gray.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    magnitude  = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
    magnitude  = cv2.GaussianBlur(magnitude, (15, 15), 0)
    norm       = cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX).astype(np.float32)
    score      = float(np.percentile(norm, 90))
    return {"anomaly_map": norm, "score": score, "method": "dft_fallback"}


def run_deep_tamper(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Main entry-point for deep-learning tamper localization.

    Args:
        preprocessed: Output dict from preprocessing.preprocess_image()

    Returns:
        {
          'anomaly_map': float32 HxW normalized [0,1] tamper probability map,
          'score'      : float overall deep-learning tamper score [0,1],
          'method'     : str describing which method was used,
        }
    """
    image_bgr = preprocessed["original"]
    H, W      = image_bgr.shape[:2]
    anomaly_map = np.zeros((H, W), dtype=np.float32)

    # ── Try deep-learning path ───────────────────────────────────────────────
    try:
        import torch
        from sklearn.decomposition import PCA as _PCA   # validate sklearn available

        device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[DeepTamper] Using device: {device}")

        # Check if pre-trained supervised model weights exist
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        weights_path = os.path.join(root_dir, "models", "deep_tamper_model.pth")
        if not os.path.exists(weights_path):
            weights_path = os.path.abspath("models/deep_tamper_model.pth")

        if os.path.exists(weights_path):
            logger.info(f"[DeepTamper] Found supervised weights at {weights_path}. Running model inference.")
            try:
                model = TamperSegNet().to(device)
                state_dict = torch.load(weights_path, map_location=device)
                model.load_state_dict(state_dict, strict=False)   # strict=False tolerates minor key mismatches
                model.eval()

                # Preprocess image for supervised inference
                rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                input_size = 256
                resized = cv2.resize(rgb, (input_size, input_size))
                img_tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0

                # Normalize with ImageNet stats
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img_tensor = (img_tensor - mean) / std
                img_tensor = img_tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    pred = model(img_tensor)                     # (1, 1, H', W')
                    pred = pred.squeeze(0).squeeze(0).cpu().numpy()  # (H', W')

                # Resize predicted mask back to original resolution
                anomaly_map = cv2.resize(pred, (W, H))
                anomaly_map = np.clip(anomaly_map, 0, 1).astype(np.float32)
                score = float(np.percentile(anomaly_map, 95))
                score = float(np.clip(score, 0, 1))

                logger.info(f"[DeepTamper] Score={score:.3f} | Method=Supervised_TamperSegNet")
                return {
                    "anomaly_map": anomaly_map,
                    "score"      : score,
                    "method"     : "Supervised_TamperSegNet"
                }
            except Exception as model_err:
                logger.warning(f"[DeepTamper] Supervised model failed ({model_err}), "
                               "falling back to ResNet34+PCA.")

        # ── Self-supervised fallback: ResNet34 + PCA ─────────────────────────
        model   = _build_encoder().to(device)

        # Extract patches
        patches_info = _extract_patches(image_bgr, PATCH_SIZE, PATCH_STRIDE)
        patch_imgs   = [p for (p, cy, cx) in patches_info]
        centres      = [(cy, cx) for (_, cy, cx) in patches_info]

        logger.info(f"[DeepTamper] Extracted {len(patch_imgs)} patches.")

        if len(patch_imgs) < PCA_COMPONENTS + 1:
            return {**_fallback_anomaly_map(preprocessed), "method": "dft_fallback"}

        # Batch-wise feature extraction
        all_features = []
        with torch.no_grad():
            for start in range(0, len(patch_imgs), BATCH_SIZE):
                batch_bgr    = patch_imgs[start:start+BATCH_SIZE]
                batch_tensor = _patches_to_tensor(batch_bgr, RESIZE_INPUT).to(device)
                feats        = model(batch_tensor)          # (B, 256)
                all_features.append(feats.cpu().numpy())

        features = np.vstack(all_features)   # (N, 256)
        logger.info(f"[DeepTamper] Feature matrix: {features.shape}")

        # PCA anomaly scoring
        errors = _pca_anomaly(features, PCA_COMPONENTS)

        # Normalize errors to [0,1]
        e_min, e_max = errors.min(), errors.max()
        if e_max - e_min < 1e-8:
            norm_errors = np.zeros_like(errors)
        else:
            norm_errors = (errors - e_min) / (e_max - e_min)

        # Paint onto the full-resolution anomaly map
        radius = PATCH_SIZE // 2
        for idx, (cy, cx) in enumerate(centres):
            y1 = max(0,  cy - radius)
            y2 = min(H,  cy + radius)
            x1 = max(0,  cx - radius)
            x2 = min(W,  cx + radius)
            anomaly_map[y1:y2, x1:x2] = np.maximum(
                anomaly_map[y1:y2, x1:x2],
                norm_errors[idx]
            )

        # Smooth and re-normalize
        anomaly_map = cv2.GaussianBlur(anomaly_map, (21, 21), 0)
        if anomaly_map.max() > 0:
            anomaly_map = (anomaly_map / anomaly_map.max()).astype(np.float32)

        score = float(np.percentile(anomaly_map, 95))
        score = float(np.clip(score, 0, 1))

        logger.info(f"[DeepTamper] Score={score:.3f} | Method=ResNet34+PCA")
        return {
            "anomaly_map": anomaly_map,
            "score"      : score,
            "method"     : "ResNet34_PCA",
        }

    except ImportError as e:
        logger.warning(f"[DeepTamper] Missing dependency ({e}). Using DFT fallback.")
        return {**_fallback_anomaly_map(preprocessed), "method": "dft_fallback"}
    except Exception as e:
        logger.error(f"[DeepTamper] Unexpected error: {e}. Using DFT fallback.")
        return {**_fallback_anomaly_map(preprocessed), "method": "dft_fallback"}
