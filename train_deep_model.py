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
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        
        # List all image files ending with .tif
        all_imgs = [f for f in os.listdir(img_dir) if f.endswith('.tif')]
        all_imgs.sort()
        
        # Keep only matching pairs where mask exists
        self.pairs = []
        for img_name in all_imgs:
            stem = os.path.splitext(img_name)[0]
            # Probe mask is .jpg, donor mask is .tif
            mask_name = f"{stem}.jpg"
            mask_path = os.path.join(mask_dir, mask_name)
            if os.path.exists(mask_path):
                self.pairs.append((img_name, mask_name))
                
        logger.info(f"Found {len(self.pairs)} valid image-mask pairs in dataset.")
        
        if limit is not None and limit < len(self.pairs):
            self.pairs = self.pairs[:limit]
            logger.info(f"Limiting dataset to first {limit} samples.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Load image
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize to 256x256
        img_resized = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        
        # Normalize and convert to tensor
        img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0
        # ImageNet normalization stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
        
        # Mask conversion: values 0 or 1
        mask_tensor = torch.from_numpy(mask_resized).float() / 255.0
        mask_tensor = (mask_tensor > 0.5).float().unsqueeze(0) # (1, 256, 256)
        
        return img_tensor, mask_tensor

def main():
    parser = argparse.ArgumentParser(description="Train Supervised TamperSegNet on Visual Forensics dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--limit", type=int, default=1000, help="Maximum number of images to load (to prevent excessive training time)")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation dataset split ratio")
    args = parser.parse_args()

    # Paths
    img_dir = os.path.abspath("datasets/copymove_img/img")
    mask_dir = os.path.abspath("datasets/copymove_annotations/probe_mask")
    
    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        logger.error("Dataset directories not found. Please ensure datasets folder structure matches instructions.")
        return

    # Dataset & DataLoader setup
    dataset = TamperDataset(img_dir, mask_dir, limit=args.limit)
    if len(dataset) == 0:
        logger.error("No valid samples loaded. Aborting.")
        return
        
    val_len = int(len(dataset) * args.val_split)
    train_len = len(dataset) - val_len
    
    train_dataset, val_dataset = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Model configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")
    
    model = TamperSegNet().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training Loop
    logger.info("Starting training loop...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (imgs, masks) in enumerate(train_loader):
            imgs, masks = imgs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(train_loader):
                logger.info(f"Epoch [{epoch+1}/{args.epochs}] | Batch [{batch_idx+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")
                
        # Validation epoch
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / max(1, len(val_loader))
        logger.info(f"Epoch [{epoch+1}/{args.epochs}] Complete! | Average Train Loss: {avg_train:.4f} | Average Val Loss: {avg_val:.4f}")
        
    # Save the model
    models_dir = os.path.abspath("models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, "deep_tamper_model.pth")
    torch.save(model.state_dict(), save_path)
    logger.info(f"Successfully saved trained model state dict to {save_path}")

if __name__ == "__main__":
    main()
