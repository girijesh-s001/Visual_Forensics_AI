import os
import argparse
import logging
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Import the shared model architecture
from modules.deep_tamper_model import TamperSegNet

class TamperDataset(Dataset):
    def __init__(self, img_dir, mask_dir, limit=None):
        self.img_dir  = img_dir
        self.mask_dir = mask_dir

        all_imgs = sorted(f for f in os.listdir(img_dir) if f.endswith(".tif"))

        self.pairs = []
        for img_name in all_imgs:
            mask_name = os.path.splitext(img_name)[0] + ".jpg"
            if os.path.exists(os.path.join(mask_dir, mask_name)):
                self.pairs.append((img_name, mask_name))

        logger.info(f"Found {len(self.pairs)} valid image-mask pairs.")

        if limit is not None and limit < len(self.pairs):
            self.pairs = self.pairs[:limit]
            logger.info(f"Limiting dataset to {limit} samples.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]
        img_bgr  = cv2.imread(os.path.join(self.img_dir,  img_name))
        img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask     = cv2.imread(os.path.join(self.mask_dir, mask_name), cv2.IMREAD_GRAYSCALE)

        img_resized  = cv2.resize(img_rgb,  (256, 256), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask,     (256, 256), interpolation=cv2.INTER_NEAREST)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor  = (torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0 - mean) / std
        mask_tensor = (torch.from_numpy(mask_resized).float() / 255.0 > 0.5).float().unsqueeze(0)

        return img_tensor, mask_tensor

def main():
    parser = argparse.ArgumentParser(description="Train TamperSegNet on the Visual Forensics dataset")
    parser.add_argument("--epochs",     type=int,   default=3,    help="Training epochs")
    parser.add_argument("--batch_size", type=int,   default=16,   help="Batch size")
    parser.add_argument("--lr",         type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--limit",      type=int,   default=1000, help="Max images to load")
    parser.add_argument("--val_split",  type=float, default=0.1,  help="Validation split ratio")
    args = parser.parse_args()

    img_dir  = os.path.abspath("datasets/copymove_img/img")
    mask_dir = os.path.abspath("datasets/copymove_annotations/probe_mask")

    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        logger.error("Dataset directories not found. Check datasets/ folder structure.")
        return

    dataset = TamperDataset(img_dir, mask_dir, limit=args.limit)
    if len(dataset) == 0:
        logger.error("No valid samples loaded. Aborting.")
        return

    val_len   = int(len(dataset) * args.val_split)
    train_len = len(dataset) - val_len
    train_dataset, val_dataset = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = TamperSegNet().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    logger.info(f"Training on {device}")

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch_idx, (imgs, masks) in enumerate(train_loader):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(train_loader):
                logger.info(f"Epoch [{epoch+1}/{args.epochs}] | Batch [{batch_idx+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                val_loss += criterion(model(imgs), masks).item()

        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / max(1, len(val_loader))
        logger.info(f"Epoch [{epoch+1}/{args.epochs}] | train_loss={avg_train:.4f} | val_loss={avg_val:.4f}")

    models_dir = os.path.abspath("models")
    os.makedirs(models_dir, exist_ok=True)
    save_path  = os.path.join(models_dir, "deep_tamper_model.pth")
    torch.save(model.state_dict(), save_path)
    logger.info(f"Saved model to {save_path}")


if __name__ == "__main__":
    main()
