"""Read-only scoring primitives for identified arrays."""
from itertools import combinations
from types import FunctionType

import numpy as np

from .composition import basis
from ._frozen_statistics import compare_view


def checkpoint_epoch(values):
    """Index of the earliest lowest validation MAE."""
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing validation history or nonfinite MAE")
    return int(np.argmin(values))


def paired_bootstrap(control, candidate, compositions, *, draws=2000, seed=20261126,
                     minimum_pct=None, minimum_wins=None):
    """CNS7B-style paired cluster interval on already aligned absolute errors."""
    control, candidate = map(lambda x: np.asarray(x, dtype=np.float64), (control, candidate))
    if (control.shape != candidate.shape or control.ndim != 2 or control.shape[0] < 2
            or control.shape[1] != len(compositions) or not len(compositions)
            or not np.isfinite(control).all() or not np.isfinite(candidate).all()
            or (control < 0).any() or (candidate < 0).any()):
        raise ValueError("Need two aligned seed-by-test absolute error matrices")
    adjust_family = minimum_pct
    bound = FunctionType(compare_view.__code__, {**compare_view.__globals__,
                       "ARMS": ("control", "candidate"),
                       "COMPARISONS": (("candidate", "control", adjust_family),)})
    errors = {"control":control, "candidate":candidate}
    result, = bound(errors, np.asarray(compositions), {k:v.mean(1) for k,v in errors.items()},
                    draws=draws, seed=seed, gate=False)
    result["minimum_wins"] = minimum_wins
    if minimum_pct is not None and minimum_wins is not None:
        passed = result["relative_improvement_pct"] >= minimum_pct and result["wins"] >= minimum_wins
        result["gate"] = "PASS" if passed else "FAIL"
    return result


def same_composition(target, prediction, groups, *, tie=1e-8):
    """CNS11A pooled unordered same-composition pairs and strict ranking."""
    target, prediction = np.asarray(target, dtype="float64"), np.asarray(prediction, dtype="float64")
    if target.shape != prediction.shape or target.shape != (len(groups),):
        raise ValueError("Composition identity and prediction shapes disagree")
    a, b = [], []
    for g in dict.fromkeys(groups):
        where = [ix for ix, label in enumerate(groups) if label == g]
        for i, j in combinations(where, 2):
            a.append(i)
            b.append(j)
    truth = target[a] - target[b]
    pred = prediction[a] - prediction[b]
    eligible = np.abs(truth) > tie
    wins = (np.abs(pred) > tie) & (np.sign(pred) == np.sign(truth)) & eligible
    d = pred-truth
    return {"pairs":len(truth), "eligible":int(eligible.sum()),
            "mae":float(np.abs(d).mean()) if len(d) else None,
            "rmse":float(np.sqrt(np.square(d).mean())) if len(d) else None,
            "ranking_accuracy":float(wins.sum()/eligible.sum()) if eligible.any() else None}


def fixed_balance(prediction, target, coefficients, fractions):
    """Score a supplied frozen stencil with compositions aligned to columns."""
    d = np.asarray(coefficients, dtype=np.float64)
    e = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    if d.ndim != 2 or e.shape != (d.shape[1],) or not np.allclose(d @ fractions, 0, atol=1e-12, rtol=0):
        raise ValueError("Frozen balance design does not conserve the supplied composition")
    err = d @ e
    return {"mae":float(np.abs(err).mean()),"rmse":float(np.sqrt(np.square(err).mean()))}


def global_diagnostics(error, fractions):
    error = np.asarray(error, dtype=np.float64)
    q = basis(fractions)
    parallel = q @ (q.T @ error)
    nullity = len(error)-q.shape[1]
    residual = error-parallel
    return {"rank":q.shape[1],"nullity":nullity,
            "parallel_mae":float(np.abs(parallel).mean()),
            "perp_mae":float(np.abs(residual).mean()),
            "crse":float(np.sqrt(np.square(residual).mean())),
            "df_crse":float(np.linalg.norm(residual)/np.sqrt(nullity)) if nullity else None}
