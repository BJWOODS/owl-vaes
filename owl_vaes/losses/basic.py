import torch
import torch.nn.functional as F
from torch import Tensor

import einops

def latent_reg_loss(z: Tensor, logvar: Tensor = None, target_var: float = 0.1) -> Tensor:
    """
    Latent regularization loss - Compiled for performance. (Fake KL)
    Args:
        z: Tensor of shape [b,c,h,w] representing mu if logvar is provided, otherwise the samples
        logvar: Optional log variance tensor of same shape as z
        target_var: Target variance value, only used if logvar is None
    """
    mu = z
    if logvar is not None:
        log_target_var = logvar
    else:
        log_target_var = 2 * torch.log(
            torch.tensor(target_var, device=z.device, dtype=z.dtype)
        )  # log(target_var^2)

    kl = -0.5 * (1 + log_target_var - mu.pow(2) - log_target_var.exp())
    kl = einops.reduce(kl, "b ... -> b", reduction="sum").mean()

    return kl


def vr_mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """
    VR MSE loss that averages left/right eye reconstruction error.

    Accepts tensors shaped [B,C,H,W] or [B,T,C,H,W] with C=6 where
    channels [0:3] are left RGB and [3:6] are right RGB.
    """
    if pred.ndim == 5:
        # [B,T,C,H,W]
        pred_left, pred_right = pred[:, :, :3], pred[:, :, 3:6]
        target_left, target_right = target[:, :, :3], target[:, :, 3:6]
    elif pred.ndim == 4:
        # [B,C,H,W]
        pred_left, pred_right = pred[:, :3], pred[:, 3:6]
        target_left, target_right = target[:, :3], target[:, 3:6]
    else:
        raise ValueError(f"Expected pred/target with 4 or 5 dims, got {pred.ndim}")

    mse_left = F.mse_loss(pred_left, target_left)
    mse_right = F.mse_loss(pred_right, target_right)
    return 0.5 * (mse_left + mse_right)
