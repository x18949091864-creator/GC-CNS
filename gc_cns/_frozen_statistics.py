"""Frozen functions. See SOURCE_MAP.json."""
import numpy as np
from ._validation import require


def compare_view(errors,groups,values,*,draws,seed,gate):
    """Pair every arm on the identical group resamples, conditional on the models."""
    _,idx=np.unique(groups,return_inverse=True)
    counts=np.bincount(idx)
    require(len(counts)>0,"empty evaluation view")
    sums={a:np.bincount(idx,weights=errors[a].mean(axis=0),minlength=len(counts)) for a in ARMS}
    rng=np.random.Generator(np.random.PCG64(seed))
    take=rng.integers(len(counts),size=(draws,len(counts)))
    n=counts[take].sum(1)
    boot={a:sums[a][take].sum(1)/n for a in ARMS}
    result=[]
    for cand,control,minimum in COMPARISONS:
        seed_delta=values[control]-values[cand]
        delta=float(seed_delta.mean())
        mean_control=float(values[control].mean())
        require(mean_control>0 and np.all(boot[control]>0),"relative improvement denominator is zero")
        rel=100.*delta/mean_control
        abs_boot=boot[control]-boot[cand]
        rel_boot=100*abs_boot/boot[control]
        wins=int((seed_delta>0).sum())
        def ci(x,alpha):
            return np.quantile(x,[alpha/2,1-alpha/2]).tolist()
        result.append({"candidate":cand,"control":control,"absolute_delta_eV_atom":delta,"relative_improvement_pct":rel,
                       "wins":wins,"ties":int((seed_delta==0).sum()),"seed_deltas":seed_delta.tolist(),
                       "seed_delta_sample_sd":float(seed_delta.std(ddof=1)),"groups":len(counts),"draws":draws,
                       "absolute_ci95":ci(abs_boot,.05),"relative_ci95":ci(rel_boot,.05),
                       "absolute_bonferroni_ci":ci(abs_boot,.05/3) if minimum is not None else None,
                       "relative_bonferroni_ci":ci(rel_boot,.05/3) if minimum is not None else None,
                       "minimum_pct":minimum,"minimum_wins":4 if minimum is not None else None,
                       "gate":("PASS" if rel>=minimum and wins>=4 else "FAIL")
                           if gate and minimum is not None else "NOT_APPLIED"})
    return result
