import torch
from model import SMTTransformerPretrain, SMTTransformer
import time

print("Starting custom debug...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Dummy inputs
B, T, C, H, W = 1, 4, 15, 64, 64
x = torch.rand(B, T, C, H, W).to(device)
print(f"Input shape: {x.shape}")

print("Initializing Pretrain model...")
model_pre = SMTTransformerPretrain(in_channels=C, seq_len=T).to(device)

print("Running Pretrain Forward Pass...")
start = time.time()
pred, orig = model_pre(x)
print(f"Pretrain forward pass done in {time.time()-start:.2f}s. shape: {pred.shape}")

print("Initializing Fine-tune model...")
model_ft = SMTTransformer(in_channels=C, seq_len=T, num_classes=5).to(device)

print("Running Fine-tune Forward Pass...")
start = time.time()
logits = model_ft(x)
print(f"Fine-tune forward pass done in {time.time()-start:.2f}s. shape: {logits.shape}")

