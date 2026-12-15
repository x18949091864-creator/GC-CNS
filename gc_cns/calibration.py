"""Frozen functions. See SOURCE_MAP.json."""
import math
import torch
from ._validation import require
MODES=('chemical','random','shuffled','MSE')
SCALE_RANGE=(.1,10.)


def grad_norm(loss,params,*,last=False,expected_zero=False):
    tensors = torch.autograd.grad(loss,params,retain_graph=not last,allow_unused=True)
    squares = [g.detach().double().square().sum() for g in tensors if g is not None]
    norm = float(torch.stack(squares).sum().sqrt())
    if not math.isfinite(norm) or (norm==0.)!=expected_zero:
        raise FloatingPointError("nonfinite parameter gradient or disagreement with structural nullity")
    return norm


def pooled_coefficients(records):
    """Exact full-rank nullity contributes zero energy. Else zero is an observed failure."""
    import math
    kinds = ("mae","chemical","random","shuffled")
    if not records:
        raise ValueError("missing calibration gradient records")
    for rec in records:
        values = [float(rec["gradient_norm"][k]) for k in kinds]
        if (not all(math.isfinite(v) for v in values) or values[0]<=0
                or not 1<=rec["rank"]<=rec["size"]):
            raise ValueError("invalid base gradient or numerical calibration rank")
        if rec["rank"]==rec["size"]:
            if any(v!=0 for v in values[1:]):
                raise ValueError("full row rank must give exactly zero control and CNS gradients")
        elif any(v<=0 for v in values[1:]):
            raise ValueError("unexpected zero auxiliary gradient in a nontrivial batch")
    sums = {k:math.fsum(float(r["gradient_norm"][k])**2 for r in records) for k in kinds}
    if not all(math.isfinite(v) and v>0 for v in sums.values()):
        raise ValueError("zero or nonfinite pooled gradients")
    scales = {k:math.sqrt(sums["random"]/sums[k]) for k in ("chemical","shuffled")}
    if not all(SCALE_RANGE[0]<=v<=SCALE_RANGE[1] for v in scales.values()):
        raise ValueError("pooled gradient scale outside the fixed range")
    return sums,scales,{k:.5*v for k,v in scales.items()}


def anchoring(pooled,tau,cap):
    require(set(pooled)==set(MODES) and all(math.isfinite(v) and v>0 for v in pooled.values()),
            "invalid or zero aggregate denominator")
    require(math.isfinite(tau) and 0<tau<=1 and math.isfinite(cap) and cap>0,"invalid anchor specification")
    ratios={k:pooled["random"]/pooled[k] for k in ("chemical","shuffled")}
    random=min(cap,tau*pooled["MSE"]/pooled["random"])
    weight={k:random*x for k,x in ratios.items()}|{"random":random}
    weighted={k:weight[k]*pooled[k] for k in weight}
    over={k:v/pooled["MSE"] for k,v in weighted.items()}
    target=min(tau,cap*pooled["random"]/pooled["MSE"])
    require(all(.1<=v<=10 for v in ratios.values()),"R1 scale range [0.1,10] failed")
    require(all(math.isfinite(v) and v>0 for v in weight.values()),"invalid calibrated lambda")
    require(all(math.isclose(v,weighted["random"],rel_tol=1e-12) for v in weighted.values()),
            "R1 gradient matching failed")
    require(max(over.values())<=1,"R1 weighted auxiliary / MSE exceeds 1")
    require(all(math.isclose(v,target,rel_tol=1e-12) for v in over.values()),"R3 aggregate target mismatch")
    return {"pooled_unweighted_RMS":pooled,"weighted_aux_RMS":weighted,"weighted_aux_over_MSE":over,
            "lambda":weight,"random_to_aux_RMS_ratio":ratios,"target_aux_over_MSE":target}
