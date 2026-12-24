"""The sole additional training loss. The archived F3 code supplies Q."""
import math

import torch


def rms_loss(pred, target, q):
    if (pred.numel() != target.numel() or pred.numel() == 0 or q.ndim != 2
            or q.shape[0] != pred.numel() or q.shape[1] > pred.numel()):
        raise ValueError("prediction, target and composition-basis rows disagree")
    error = pred.reshape(-1) - target.reshape(-1)
    if q.shape[1] == error.numel():
        return error[:0].sum()
    basis = torch.as_tensor(q, device=error.device, dtype=torch.float64).detach()
    error64 = error.double()
    residual = error64 - basis @ (basis.T @ error64)
    # vector_norm defines the zero subgradient at an exactly zero residual.
    return (torch.linalg.vector_norm(residual) / math.sqrt(error.numel())).to(error.dtype)
