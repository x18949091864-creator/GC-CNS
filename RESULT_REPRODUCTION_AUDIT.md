# Prediction-level result reproduction audit

The V2 scorer authenticated 184 archived prediction files by SHA256, then checked archive-row and
stable sample identities, labels, compositions, checkpoint roles, seeds and frozen sensitivity masks.
It computed metrics from the prediction and target arrays. **results/PREDICTION_REPLAY_AUDIT.json**
contains 792 per-seed/view records including bandgap subgroups, 168 aggregates, 75 paired
comparisons, 14 official gates and 50 JARVIS mechanism records.

All 14 official verdicts and win counts matched. The largest absolute difference in mean relative
improvement from a frozen report was 0.0000007112 percentage points. This is the expected scale
from historical reduction precision. The largest absolute difference in the recalculated 95%
relative interval endpoints was below 0.000000000001 percentage points. The archived metrics and
the recomputed metrics retain their separate provenance.

| Official failures retained | Frozen judgment |
|---|---|
| ALIGNN chemical versus Random | FAIL |
| JARVIS formation GC-CNS versus RMS-CNS | FAIL |
| JARVIS OPT bandgap | FAIL |
| MP PBE bandgap | FAIL |

The implementation covers seedwise MAE/RMSE, sample standard deviation across seeds, paired differences,
wins, grouped bootstrap, the fixed evaluation views, and the signed bandgap output. It computes all frozen
same-composition unordered pairs on the available JARVIS predictions, and the 2,380 cross-composition and
510 **cross_3d** certified stencils using exact archived atom-fraction coefficients and DFT differences.
The operation uses saved predictions only. It does not fit, choose or infer a model.

The mechanism figures here focus on the supplied pooled pair and fixed balance metrics. The release
does not reimplement every archived mechanism stratification, selection or exploratory permutation analysis.
Missing Last records remain absent.
