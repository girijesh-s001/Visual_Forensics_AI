import numpy as np
import cv2
import logging
import os
from typing import Dict, Any

logger = logging.getLogger(__name__)

# -- UNet segmentation head on a ResNet18 backbone --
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
                backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception:
                backbone = models.resnet18(pretrained=False)

            self.layer0 = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
            )
            self.layer1 = backbone.layer1  # 64 ch
            self.layer2 = backbone.layer2  # 128 ch
            self.layer3 = backbone.layer3  # 256 ch
            self.layer4 = backbone.layer4  # 512 ch

            self.up1   = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
            self.conv1 = nn.Sequential(nn.Conv2d(512, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU())
            self.up2   = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
            self.conv2 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
            self.up3   = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.conv3 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
            self.up4   = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.conv4 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
            self.up_final   = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
            self.final_conv = nn.Conv2d(16, 1, kernel_size=1)

        def _match_size(self, x, target):
            if x.shape[2:] != target.shape[2:]:
                x = F.interpolate(x, size=target.shape[2:], mode="bilinear", align_corners=False)
            return x

        def forward(self, x):
            x0 = self.layer0(x)
            x1 = self.layer1(x0)
            x2 = self.layer2(x1)
            x3 = self.layer3(x2)
            x4 = self.layer4(x3)

            d1 = self.conv1(torch.cat([self._match_size(self.up1(x4), x3), x3], dim=1))
            d2 = self.conv2(torch.cat([self._match_size(self.up2(d1), x2), x2], dim=1))
            d3 = self.conv3(torch.cat([self._match_size(self.up3(d2), x1), x1], dim=1))
            d4 = self.conv4(self.up4(d3))
            return torch.sigmoid(self.final_conv(self.up_final(d4)))

except ImportError:
    class TamperSegNet:
        pass


PATCH_SIZE     = 64
PATCH_STRIDE   = 48
PCA_COMPONENTS = 16
RESIZE_INPUT   = 112
BATCH_SIZE     = 64

_ENCODER_CACHE = None


def _build_encoder():
    """Load ResNet34 (up to layer3) as a frozen feature extractor. Cached after first call."""
    global _ENCODER_CACHE
    if _ENCODER_CACHE is not None:
        return _ENCODER_CACHE

    import torch
    import torch.nn as nn
    import torchvision.models as models

    class ResNet34Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            bb = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            self.stem   = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
            self.layer1 = bb.layer1
            self.layer2 = bb.layer2
            self.layer3 = bb.layer3
            self.pool   = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            return self.pool(x).view(x.size(0), -1)  # (B, 256)

    model = ResNet34Encoder()
    model.eval()
    _ENCODER_CACHE = model
    return model


def _extract_patches(image_bgr, patch_size, stride):
    """Extract overlapping patches. Returns list of (patch, cy, cx)."""
    H, W = image_bgr.shape[:2]
    ys = sorted(set(list(range(0, H - patch_size + 1, stride)) + [max(0, H - patch_size)]))
    xs = sorted(set(list(range(0, W - patch_size + 1, stride)) + [max(0, W - patch_size)]))
    return [
        (image_bgr[y:y + patch_size, x:x + patch_size], y + patch_size // 2, x + patch_size // 2)
        for y in ys for x in xs
    ]


def _patches_to_tensor(patches_bgr, resize_to):
    """Convert BGR patches to a normalised ImageNet tensor."""
    import torch
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((resize_to, resize_to)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return torch.stack([tf(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in patches_bgr])


def _pca_anomaly(features, n_components):
    """Fit PCA on feature rows and return per-row reconstruction error."""
    from sklearn.decomposition import PCA
    n_comp = min(n_components, features.shape[0] - 1, features.shape[1])
    if n_comp < 1:
        return np.zeros(features.shape[0])
    pca   = PCA(n_components=n_comp, svd_solver="randomized")
    proj  = pca.fit_transform(features)
    recon = pca.inverse_transform(proj)
    return np.linalg.norm(features - recon, axis=1)


def _fallback_anomaly_map(preprocessed):
    """DFT frequency fallback when torch/sklearn are unavailable."""
    gray      = preprocessed["gray"]
    dft       = cv2.dft(gray.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    magnitude = cv2.GaussianBlur(cv2.magnitude(dft[:, :, 0], dft[:, :, 1]), (15, 15), 0)
    norm      = cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX).astype(np.float32)
    return {"anomaly_map": norm, "score": float(np.percentile(norm, 90)), "method": "dft_fallback"}


def run_deep_tamper(preprocessed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Deep-learning tamper localization.

    Tries in order:
      1. Supervised TamperSegNet — if weights exist at models/deep_tamper_model.pth
      2. Self-supervised ResNet34 + PCA reconstruction error
      3. DFT frequency fallback if torch/sklearn are missing

    Args:
        preprocessed: dict from preprocessing.preprocess_image()

    Returns:
        anomaly_map : float32 HxW heatmap [0, 1]
        score       : overall tamper score [0, 1]
        method      : which path was taken
    """
    image_bgr   = preprocessed["original"]
    H, W        = image_bgr.shape[:2]
    anomaly_map = np.zeros((H, W), dtype=np.float32)

    try:
        import torch
        from sklearn.decomposition import PCA  # confirm sklearn is available

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[DeepTamper] device={device}")

        root_dir     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        weights_path = os.path.join(root_dir, "models", "deep_tamper_model.pth")
        if not os.path.exists(weights_path):
            weights_path = os.path.abspath("models/deep_tamper_model.pth")

        if os.path.exists(weights_path):
            logger.info(f"[DeepTamper] Loading supervised weights from {weights_path}")
            try:
                model = TamperSegNet().to(device)
                model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
                model.eval()

                rgb     = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (256, 256))
                t       = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0
                mean    = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std     = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                t       = ((t - mean) / std).unsqueeze(0).to(device)

                with torch.no_grad():
                    pred = model(t).squeeze(0).squeeze(0).cpu().numpy()

                anomaly_map = np.clip(cv2.resize(pred, (W, H)), 0, 1).astype(np.float32)
                score       = float(np.clip(np.percentile(anomaly_map, 95), 0, 1))
                logger.info(f"[DeepTamper] score={score:.3f} method=Supervised_TamperSegNet")
                return {"anomaly_map": anomaly_map, "score": score, "method": "Supervised_TamperSegNet"}

            except Exception as e:
                logger.warning(f"[DeepTamper] Supervised model failed ({e}), falling back to ResNet34+PCA")

        # Self-supervised: patch features → PCA anomaly
        encoder      = _build_encoder().to(device)
        patches_info = _extract_patches(image_bgr, PATCH_SIZE, PATCH_STRIDE)
        patch_imgs   = [p for (p, _, _) in patches_info]
        centres      = [(cy, cx) for (_, cy, cx) in patches_info]

        logger.info(f"[DeepTamper] {len(patch_imgs)} patches extracted")

        if len(patch_imgs) < PCA_COMPONENTS + 1:
            return {**_fallback_anomaly_map(preprocessed), "method": "dft_fallback"}

        all_features = []
        with torch.no_grad():
            for start in range(0, len(patch_imgs), BATCH_SIZE):
                batch = _patches_to_tensor(patch_imgs[start:start + BATCH_SIZE], RESIZE_INPUT).to(device)
                all_features.append(encoder(batch).cpu().numpy())

        features    = np.vstack(all_features)
        errors      = _pca_anomaly(features, PCA_COMPONENTS)

        e_min, e_max = errors.min(), errors.max()
        norm_errors  = np.zeros_like(errors) if (e_max - e_min) < 1e-8 else (errors - e_min) / (e_max - e_min)

        radius = PATCH_SIZE // 2
        for idx, (cy, cx) in enumerate(centres):
            y1, y2 = max(0, cy - radius), min(H, cy + radius)
            x1, x2 = max(0, cx - radius), min(W, cx + radius)
            anomaly_map[y1:y2, x1:x2] = np.maximum(anomaly_map[y1:y2, x1:x2], norm_errors[idx])

        anomaly_map = cv2.GaussianBlur(anomaly_map, (21, 21), 0)
        if anomaly_map.max() > 0:
            anomaly_map = (anomaly_map / anomaly_map.max()).astype(np.float32)

        score = float(np.clip(np.percentile(anomaly_map, 95), 0, 1))
        logger.info(f"[DeepTamper] score={score:.3f} method=ResNet34+PCA")
        return {"anomaly_map": anomaly_map, "score": score, "method": "ResNet34_PCA"}

    except ImportError as e:
        logger.warning(f"[DeepTamper] Missing dependency ({e}), using DFT fallback")
        return {**_fallback_anomaly_map(preprocessed), "method": "dft_fallback"}
    except Exception as e:
        logger.error(f"[DeepTamper] Unexpected error: {e}, using DFT fallback")
        return {**_fallback_anomaly_map(preprocessed), "method": "dft_fallback"}
