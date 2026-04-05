import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MultiTemporalSatelliteDataset
from model import SMTTransformerPretrain
from utils import CombinedLoss, generate_random_mask
import os
import matplotlib.pyplot as plt

def pretrain():
    # Hyperparameters
    batch_size = 4
    epochs = 10 # Updated to 10 as requested
    learning_rate = 1e-4
    seq_len = 4
    channels = 15
    img_size = 64 # Reduced for quick testing, normal is 256
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    print("Initializing dataset...")
    dataset = MultiTemporalSatelliteDataset(num_samples=20, seq_len=seq_len, img_size=img_size, channels=channels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model
    print("Initializing model...")
    model = SMTTransformerPretrain(in_channels=channels, seq_len=seq_len).to(device)
    
    # Optimizer & Loss
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    # λ_seg=0 since we only do SSL here
    criterion = CombinedLoss(lambda_seg=0.0, lambda_ssl=1.0)
    
    print("Starting Pretraining (Masked Image Modeling)...")
    history = {'loss': []}
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(dataloader):
            images = batch['image'].to(device) # [B, T, C, H, W]
            B = images.shape[0]
            T_seq = images.shape[1]
            
            # Number of patches depends on smallest patch size. 
            # Default in our model is 4x4.
            num_patches = (img_size // 4) * (img_size // 4)
            
            # Generate mask [B, N_patches]
            mask = generate_random_mask(B, num_patches, mask_ratio=0.4).to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            pred_patches, original_patches = model(images, mask=mask)
            
            # Expand mask across time sequence [B*T, N_patches]
            mask_for_loss = mask.unsqueeze(1).repeat(1, T_seq, 1).view(B * T_seq, -1)
            
            # Calculate MSE on masked patches via CombinedLoss
            loss = criterion(logits=None, targets=None, 
                             reconstructed_patches=pred_patches, 
                             original_patches=original_patches, 
                             mask=mask_for_loss)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            print(f"Epoch [{epoch+1}/{epochs}], Step [{batch_idx+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
        history['loss'].append(avg_loss)
        
    print("Pretraining completed.")
    # In real scenario: torch.save(model.state_dict(), 'smt_pretrained.pth')
    
    # Plotting
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), history['loss'], marker='o', color='purple', label='MIM Reconstruction Loss')
    plt.title('Self-Supervised Pretraining Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('pretraining_loss.png')
    print("Saved pretraining graph to 'pretraining_loss.png'.")
    
if __name__ == "__main__":
    pretrain()
