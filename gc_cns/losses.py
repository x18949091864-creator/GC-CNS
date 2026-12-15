"""Frozen functions. See SOURCE_MAP.json."""
import math
from time import perf_counter
import torch
from .composition import basis, control_bases


def auxiliary_loss(pred,target,q):
    if pred.numel()!=target.numel() or pred.numel()==0 or q.ndim!=2 or q.shape[0]!=pred.numel():
        raise ValueError("prediction, target and composition-basis rows disagree")
    e = pred.reshape(-1)-target.reshape(-1)
    if q.shape[1]==e.numel():
        return e[:0].sum()  # Exact zero, with a zero gradient through every residual.
    q = torch.as_tensor(q,device=e.device,dtype=torch.float64).detach()
    e64 = e.double()
    return (e64-q@(q.T@e64)).abs().mean().to(e.dtype)


def project(composition,mode,seed,step,profile=None):
    start = perf_counter()
    q = basis(composition)
    if profile is not None:
        profile["svd_seconds"] = perf_counter()-start
        profile["rank"] = q.shape[1]
    if mode=="chemical":
        return q
    if mode not in ("random","shuffled"):
        raise ValueError("unknown CNS projection mode")
    start = perf_counter()
    shuffled,random,_ = control_bases(q,seed,step)
    if profile is not None:
        profile["control_basis_seconds"] = perf_counter()-start
    return random if mode=="random" else shuffled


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
