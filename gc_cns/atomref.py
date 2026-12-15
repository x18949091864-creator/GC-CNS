"""Full-training elemental reference fit adapted from CNS16B."""
import numpy as np


def fit_reference(fractions, target):
    """Apply the frozen FP64 truncated pseudoinverse to training rows."""
    c = np.asarray(fractions, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if (c.ndim != 2 or c.shape != (y.size, 118) or not y.size or y.ndim != 1
            or not np.isfinite(c).all() or not np.isfinite(y).all()
            or (c < 0).any() or not np.allclose(c.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError("AtomRef requires finite training labels and 118-column elemental fractions")
    active = c.any(0)
    q, s, vt = np.linalg.svd(c[:, active], full_matrices=False)
    keep = s > s[0] * 1e-10
    mu = np.zeros(118, dtype=np.float64)
    mu[active] = vt[keep].T @ ((q[:, keep].T @ y) / s[keep])
    return mu, int(keep.sum())
