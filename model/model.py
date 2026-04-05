import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScalePatchEmbedding(nn.Module):
    """
    Extracts multi-scale features for spatial-spectral embedding.
    """
    def __init__(self, in_channels=15, embed_dim=256, patch_sizes=[4, 8]):
        super().__init__()
        self.patch_sizes = patch_sizes
        self.embed_dim = embed_dim
        
        # Parallel embedding layers for different patch sizes
        self.projs = nn.ModuleList([
             nn.Conv2d(in_channels, embed_dim // len(patch_sizes), kernel_size=ps, stride=ps)
             for ps in patch_sizes
        ])
        
        # Linear layer to fuse multi-scale features
        self.fusion = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        # x is [B*T, C, H, W]
        B_T, C, H, W = x.shape
        
        features = []
        for i, proj in enumerate(self.projs):
            # [B*T, embed_dim/n, H/ps, W/ps]
            feat = proj(x)
            # Flatten spatial dimensions
            feat = feat.flatten(2).transpose(1, 2) # [B*T, N_ps, embed_dim/n]
            
            # To fuse multi-scale, we need to interpolate small components to match large N
            # Number of patches is determined by smallest patch size (largest N)
            # This is a simplified fusion: in a real implementation we might use a small transformer or adaptive pooling.
            # Here we will interpolate spatial features to the largest resolution (smallest patch size)
            
            # Reshape back to [B*T, embed_dim/n, H/ps, W/ps]
            feat_spatial = feat.transpose(1, 2).view(B_T, -1, H // self.patch_sizes[i], W // self.patch_sizes[i])
            
            # Interpolate to the resolution of the smallest patch size
            target_H, target_W = H // min(self.patch_sizes), W // min(self.patch_sizes)
            if feat_spatial.shape[-2:] != (target_H, target_W):
                feat_spatial = F.interpolate(feat_spatial, size=(target_H, target_W), mode='bilinear', align_corners=False)
            
            feat = feat_spatial.flatten(2).transpose(1, 2) # [B*T, N_max, embed_dim/n]
            features.append(feat)
            
        # Concatenate along feature dimension
        out = torch.cat(features, dim=-1) # [B*T, N_max, embed_dim]
        out = self.fusion(out)
        
        # Return N_max which is related to smallest patch size
        target_H, target_W = H // min(self.patch_sizes), W // min(self.patch_sizes)
        return out, (target_H, target_W)

class TemporalSpectralAttention(nn.Module):
    """
    Block that computes cross-channel (spectral) and sequence (temporal) attention.
    """
    def __init__(self, embed_dim=256, num_heads=8, seq_len=4):
        super().__init__()
        self.num_heads = num_heads
        
        # Temporal Attention (across T)
        self.temp_norm1 = nn.LayerNorm(embed_dim)
        self.temp_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.temp_norm2 = nn.LayerNorm(embed_dim)
        self.temp_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        
        # Spectral Attention (Standard ViT self-attention across spatial patches intrinsically models bands if embed captures bands directly, otherwise spectral specifically)
        # Here we follow a standard self-attention block to refine features across patches
        self.spec_norm1 = nn.LayerNorm(embed_dim)
        self.spec_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.spec_norm2 = nn.LayerNorm(embed_dim)
        self.spec_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, x, T):
        # x is [B*T, N, D]
        B_T, N, D = x.shape
        B = B_T // T
        
        # --- Spectral/Spatial Attention ---
        # Refines features within each image
        x_spec = self.spec_norm1(x)
        attn_out, _ = self.spec_attn(x_spec, x_spec, x_spec)
        x = x + attn_out
        x = x + self.spec_mlp(self.spec_norm2(x))
        
        # --- Temporal Attention ---
        # Refines features across time for each spatial patch
        # Reshape to [B*N, T, D]
        x_temp = x.view(B, T, N, D).permute(0, 2, 1, 3).reshape(B * N, T, D)
        
        x_temp_norm = self.temp_norm1(x_temp)
        attn_out_temp, _ = self.temp_attn(x_temp_norm, x_temp_norm, x_temp_norm)
        x_temp = x_temp + attn_out_temp
        x_temp = x_temp + self.temp_mlp(self.temp_norm2(x_temp))
        
        # Reshape back to [B*T, N, D]
        x = x_temp.view(B, N, T, D).permute(0, 2, 1, 3).reshape(B * T, N, D)
        
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, depth=4, embed_dim=256, num_heads=8, seq_len=4):
         super().__init__()
         self.blocks = nn.ModuleList([
             TemporalSpectralAttention(embed_dim, num_heads, seq_len)
             for _ in range(depth)
         ])
         self.norm = nn.LayerNorm(embed_dim)
         
    def forward(self, x, T):
        for block in self.blocks:
            x = block(x, T)
        return self.norm(x)

class UNetDecoder(nn.Module):
    """
    decoder for segmentation combining encoder features using skip connections.
    """
    def __init__(self, embed_dim=256, num_classes=5):
        super().__init__()
        # Simplified decoder converting patch embeddings back to image resolution
        self.upconv1 = nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=2, stride=2)
        self.conv1 = nn.Sequential(
            nn.Conv2d(embed_dim // 2, embed_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True)
        )
        
        self.upconv2 = nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(embed_dim // 4, embed_dim // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        self.final_conv = nn.Conv2d(embed_dim // 4, num_classes, kernel_size=1)

    def forward(self, x, spatial_dims):
        # x is [B, N, D] expected to correspond to spatial_dims
        B, N, D = x.shape
        H, W = spatial_dims
        
        # Reshape to spatial map
        x = x.transpose(1, 2).view(B, D, H, W) # [B, D, H, W]
        
        # Upsample 1
        x = self.upconv1(x)
        x = self.conv1(x)
        
        # Upsample 2
        x = self.upconv2(x)
        x = self.conv2(x)
        
        # Final prediction
        logits = self.final_conv(x)
        return logits

class SMTTransformerPretrain(nn.Module):
    """
    Self-supervised setup using Masked Image Modeling
    """
    def __init__(self, in_channels=15, seq_len=4, embed_dim=256, patch_sizes=[4, 8]):
        super().__init__()
        self.patch_embed = MultiScalePatchEmbedding(in_channels, embed_dim, patch_sizes)
        
        # Positional Encoding
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, embed_dim)) # Large enough N
        
        self.encoder = TransformerEncoder(depth=4, embed_dim=embed_dim, seq_len=seq_len)
        
        # Decoder for MIM (predicts original pixel values of smallest patch size)
        base_patch_size = min(patch_sizes)
        target_dim = base_patch_size * base_patch_size * in_channels
        self.mim_head = nn.Linear(embed_dim, target_dim)

    def forward(self, x, mask=None):
        B, T, C, H, W = x.shape
        x_flat = x.view(B*T, C, H, W)
        
        # Patch embedding
        x_embed, spatial_dims = self.patch_embed(x_flat) # [B*T, N, D]
        _, N, D = x_embed.shape
        
        # Add positional embedding
        x_embed = x_embed + self.pos_embed[:, :N, :]
        
        # If pretraining, apply mask [B, N]
        if mask is not None:
             # Mask application logic
             # Mask is [B, N], but x_embed is [B*T, N, D]
             # We repeat mask across time
             mask_t = mask.unsqueeze(1).repeat(1, T, 1).view(B*T, N)
             
             # Replace masked tokens with a learnable mask token
             mask_token = nn.Parameter(torch.zeros(1, 1, D)).to(x.device)
             x_embed = torch.where(mask_t.unsqueeze(-1).expand_as(x_embed) == 1, mask_token, x_embed)
        
        # Encode
        features = self.encoder(x_embed, T) # [B*T, N, D]
        
        # MIM prediction
        pred_patches = self.mim_head(features) # [B*T, N, P*P*C]
        
        # To compute loss, we need original patches.
        # Compute them here for convenience
        base_patch_size = min(self.patch_embed.patch_sizes)
        # Unfold image to get patches [B*T, C, H, W] -> [B*T, N, P*P*C]
        original_patches = F.unfold(x_flat, kernel_size=base_patch_size, stride=base_patch_size)
        original_patches = original_patches.transpose(1, 2) # [B*T, N, P*P*C]
        
        return pred_patches, original_patches


class SMTTransformer(nn.Module):
    """
    Main model for fine-tuning segmentation/change detection
    """
    def __init__(self, in_channels=15, seq_len=4, num_classes=5, embed_dim=256, patch_sizes=[4, 8]):
        super().__init__()
        self.patch_embed = MultiScalePatchEmbedding(in_channels, embed_dim, patch_sizes)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, embed_dim))
        
        self.encoder = TransformerEncoder(depth=6, embed_dim=embed_dim, seq_len=seq_len)
        
        # We can aggregate temporal features before decoding:
        # Simple approach: mean pool across time channels
        self.decoder = UNetDecoder(embed_dim=embed_dim, num_classes=num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x_flat = x.view(B*T, C, H, W)
        
        x_embed, spatial_dims = self.patch_embed(x_flat)
        _, N, D = x_embed.shape
        
        x_embed = x_embed + self.pos_embed[:, :N, :]
        
        # Encoder features: [B*T, N, D]
        features = self.encoder(x_embed, T)
        
        # Temporal aggregation (mean over time) to get single segmentation map per sequence
        # Reshape to [B, T, N, D]
        features = features.view(B, T, N, D)
        features_aggregated = features.mean(dim=1) # [B, N, D]
        
        # Decoder produces segmentation map
        logits = self.decoder(features_aggregated, spatial_dims) # [B, num_classes, H, W]
        
        # Ensure output size matches input H, W exactly
        if logits.shape[-2:] != (H, W):
             logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)
             
        return logits
