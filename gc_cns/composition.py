"""Frozen functions. See SOURCE_MAP.json."""
import numpy as np


def composition(z):
    z = np.asarray(z, dtype=np.int64)
    if z.ndim != 1 or not len(z) or z.min() < 1 or z.max() > 118:
        raise ValueError('invalid atomic numbers')
    return np.bincount(z, minlength=119)[1:].astype(np.float64) / len(z)


def basis(c):
    c = np.asarray(c, dtype=np.float64)
    if c.ndim != 2 or not len(c) or not np.isfinite(c).all() or (c < 0).any() or not np.allclose(c.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError('invalid composition matrix')
    u,s,_ = np.linalg.svd(c[:, np.any(c != 0, axis=0)], full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-10))
    return np.ascontiguousarray(u[:, :rank])


def control_bases(q, seed, step):
    """Independent streams for shuffle and random subspace; CPU FP64."""
    q=np.asarray(q,dtype=np.float64); b,r=q.shape
    if not 1<=r<=b or not np.isfinite(q).all(): raise ValueError('invalid Q')
    one=np.ones(b)/np.sqrt(b)
    if not np.allclose(q.T@q,np.eye(r),atol=1e-8,rtol=0) or np.linalg.norm(one-q@(q.T@one))>1e-8: raise ValueError('Q orthogonality/constant mismatch')
    perm=np.random.default_rng(np.random.SeedSequence([seed,step,3])).permutation(b)
    qs=np.ascontiguousarray(q[perm])
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,4]))
    # First column fixes the constant direction. Centered Gaussian columns span a Haar subspace of 1-perp.
    if r==1: qr=one[:,None]
    else:
        a=rng.standard_normal((b,r-1)); a-=a.mean(axis=0)
        u,rr=np.linalg.qr(a,mode='reduced')
        if np.min(np.abs(np.diag(rr)))<1e-12: raise ValueError('random basis numerically degenerate')
        qr=np.column_stack((one,u))
    for x in (qs,qr):
        if not np.allclose(x.T@x,np.eye(r),atol=1e-8,rtol=0) or np.linalg.norm(one-x@(x.T@one))>1e-8: raise ValueError('control basis invalid')
    return qs,np.ascontiguousarray(qr),perm
