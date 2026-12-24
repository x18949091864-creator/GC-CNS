"""Frozen DBCS construction and loss, extracted from the original run driver."""
import time
import numpy as np
import torch
from scipy.linalg import qr, solve

def dbcs(c,q):
    """Rows are normalized fundamental balances against QR-selected phase rows."""
    start=time.perf_counter()
    n,r=q.shape
    if n==r:
        return np.empty((0,n)),dict(nullity=0,contrast_rank=0,coverage=1.,balance_residual=0.,
            mean_support=0.,max_support=0,condition=1.,seconds=time.perf_counter()-start)
    _,_,p=qr(q.T,mode='economic',pivoting=True,check_finite=False)
    a,b=p[:r],np.sort(p[r:])
    condition=float(np.linalg.cond(q[a]))
    if not np.isfinite(condition) or condition>1e8:
        raise ValueError(f'DBCS ill-conditioned pivot block {condition}')
    coef=solve(q[a].T,q[b].T,check_finite=False).T
    d=np.zeros((len(b),n))
    d[:,a]=-coef
    d[np.arange(len(b)),b]=1
    # Only suppress roundoff-level zeros. The residual is verified after normalization.
    d[np.abs(d)<1e-13]=0
    d/=np.abs(d).sum(1,keepdims=True)
    residual=float(np.abs(d@c).max())
    if residual>1e-9 or not np.allclose(np.abs(d).sum(1),1,atol=1e-13,rtol=0):
        raise ValueError(f'DBCS composition residual {residual}')
    # Every nonpivot row has its own nonzero identity-column entry.
    assert np.all(d[np.arange(len(b)),b]>0)
    support=np.count_nonzero(d,axis=1)
    return d,dict(nullity=len(b),contrast_rank=len(b),coverage=1.,balance_residual=residual,
             mean_support=float(support.mean()),max_support=int(support.max()),condition=condition,
             seconds=time.perf_counter()-start)

def direct(pred,y,d):
    e=pred.reshape(-1)-y.reshape(-1)
    if not len(d):
        return e[:0].sum()
    a=torch.as_tensor(d,dtype=torch.float64,device=e.device)
    return (a@e.double()).abs().mean().to(e.dtype)
