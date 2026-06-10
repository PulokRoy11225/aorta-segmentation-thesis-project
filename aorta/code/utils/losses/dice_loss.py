import torch
import torch.nn.functional as F

def dice_loss(score, target):
    target = target.float()
    
   

    
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    
    # print(f"Dice损失计算: intersect={intersect.item():.6f}, y_sum={y_sum.item():.6f}, z_sum={z_sum.item():.6f}, loss={loss.item():.6f}")

    return loss


import torch

