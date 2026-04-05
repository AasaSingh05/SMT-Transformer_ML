import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MultiTemporalSatelliteDataset
from model import SMTTransformer
from utils import CombinedLoss, calculate_dice, calculate_iou
import os
import matplotlib.pyplot as plt

def train():
    # Hyperparameters
    batch_size = 4
    epochs = 10 # Updated to 10 as requested
    learning_rate = 1e-4
    seq_len = 4
    channels = 15
    num_classes = 5
    img_size = 64 # Reduced for testing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    print("Initializing dataset...")
    dataset = MultiTemporalSatelliteDataset(num_samples=20, seq_len=seq_len, img_size=img_size, channels=channels, num_classes=num_classes)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model
    print("Initializing fine-tuning model...")
    model = SMTTransformer(in_channels=channels, seq_len=seq_len, num_classes=num_classes).to(device)
    
    # Ideally, load pretrained weights here:
    # pretrained_dict = torch.load('smt_pretrained.pth')
    # model.encoder.load_state_dict(pretrained_dict['encoder'])
    
    # Optimizer & Loss
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    # Full loss logic: Lambda_seg=1.0, Lambda_ssl=0.0 since we are fine-tuning supervised
    criterion = CombinedLoss(lambda_seg=1.0, lambda_ssl=0.0)
    
    print("Starting Fine-tuning (Segmentation)...")
    history = {'loss': [], 'dice': [], 'iou': []}
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        
        for batch_idx, batch in enumerate(dataloader):
            images = batch['image'].to(device) # [B, T, C, H, W]
            labels = batch['label'].to(device) # [B, H, W]
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(images) # [B, K, H, W]
            
            # Compute loss
            loss = criterion(logits=logits, targets=labels)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            # Metrics
            dice = calculate_dice(logits, labels, num_classes)
            iou = calculate_iou(logits, labels, num_classes)
            
            total_loss += loss.item()
            total_dice += dice
            total_iou += iou
            
        avg_loss = total_loss / len(dataloader)
        avg_dice = total_dice / len(dataloader)
        avg_iou = total_iou / len(dataloader)
        
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} | Dice: {avg_dice:.4f} | IoU: {avg_iou:.4f}")
        
        # Record metrics for plotting
        history['loss'].append(avg_loss)
        history['dice'].append(avg_dice)
        history['iou'].append(avg_iou)
        
    print("Fine-tuning completed.")
    
    # Plotting
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history['loss'], marker='o', color='red', label='Loss')
    plt.title('Fine-tuning Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), history['dice'], marker='s', color='blue', label='Dice Score (Accuracy)')
    plt.plot(range(1, epochs + 1), history['iou'], marker='^', color='green', label='IoU')
    plt.title('Fine-tuning Accuracy Metrics over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Score')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('fine_tuning_metrics.png')
    print("Saved training graph to 'fine_tuning_metrics.png'.")
    
if __name__ == "__main__":
    train()
