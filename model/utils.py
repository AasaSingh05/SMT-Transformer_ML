import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation.
    Computes 1 - Dice Score.
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits: [B, C, H, W] - model outputs (unnormalized)
        targets: [B, H, W] - ground truth labels
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        
        # Convert targets to one-hot: [B, C, H, W]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
        
        dims = (2, 3) # Reduce over spatial dimensions
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)
        
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        # Average over classes and batch
        return 1.0 - dice_score.mean()


class CombinedLoss(nn.Module):
    """
    Combined Loss for Training (Segmentation + Self-Supervised loss optionally)
    L = λ1 * L_seg + λ2 * L_ssl
    """
    def __init__(self, lambda_seg=1.0, lambda_ssl=1.0):
        super().__init__()
        self.lambda_seg = lambda_seg
        self.lambda_ssl = lambda_ssl
        self.dice_loss = DiceLoss()
        self.mse_loss = nn.MSELoss()

    def forward(self, logits, targets, reconstructed_patches=None, original_patches=None, mask=None):
        loss_seg = self.dice_loss(logits, targets) if logits is not None else 0.0
        
        loss_ssl = 0.0
        if reconstructed_patches is not None and original_patches is not None and mask is not None:
             # Calculate MSE only on masked patches
             # mask: [B, N] where N is number of patches. 1 means masked.
             mask_expanded = mask.unsqueeze(-1).expand_as(reconstructed_patches)
             loss_ssl = F.mse_loss(reconstructed_patches[mask_expanded == 1], original_patches[mask_expanded == 1])
             
        return self.lambda_seg * loss_seg + self.lambda_ssl * loss_ssl

def calculate_iou(logits, targets, num_classes):
    """
    Calculate mean Intersection over Union (IoU)
    """
    preds = torch.argmax(logits, dim=1)
    ious = []
    
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = targets == cls
        
        intersection = (pred_inds & target_inds).sum().item()
        union = pred_inds.sum().item() + target_inds.sum().item() - intersection
        
        if union > 0:
            ious.append(intersection / union)
            
    return sum(ious) / len(ious) if ious else 0.0

def calculate_dice(logits, targets, num_classes, smooth=1e-6):
     """
     Calculate mean Dice score
     """
     preds = torch.argmax(logits, dim=1)
     dices = []
     for cls in range(num_classes):
          pred_inds = preds == cls
          target_inds = targets == cls
          
          intersection = (pred_inds & target_inds).sum().item()
          cardinality = pred_inds.sum().item() + target_inds.sum().item()
          dice = (2. * intersection + smooth) / (cardinality + smooth)
          dices.append(dice)
          
     return sum(dices)/len(dices)

def generate_random_mask(batch_size, num_patches, mask_ratio=0.4):
    """
    Generates a boolean mask for Masked Image Modeling.
    Args:
        batch_size: B
        num_patches: Total number of patches (e.g. (H/P) * (W/P))
        mask_ratio: Percentage of patches to mask (paper suggests ~40%)
    Returns:
        mask: Tensor of shape [B, num_patches]. 1 indicates masked, 0 indicates unmasked.
    """
    len_keep = int(num_patches * (1 - mask_ratio))
    
    noise = torch.rand(batch_size, num_patches)
    # Sort noise to get indices
    ids_shuffle = torch.argsort(noise, dim=1)
    
    mask = torch.ones(batch_size, num_patches)
    # The first 'len_keep' elements will be unmasked (0)
    for b in range(batch_size):
        mask[b, ids_shuffle[b, :len_keep]] = 0
        
    return mask.bool()
