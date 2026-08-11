import torch
import torch.nn as nn
import torch.nn.functional as F

def mse_loss(pred, target):
    return F.mse_loss(pred, target)

def poisson_nll_loss(pred, target, eps=1e-8):
    # pred must be > 0 (softplus output ensures this); target = observed counts
    return F.poisson_nll_loss(pred, target, log_input=False, full=True, eps=eps)

def weighted_poisson_nll_loss(pred, target, weight_map, eps=1e-8):
    elementwise = pred - target * torch.log(pred + eps)
    return (elementwise * weight_map).mean()