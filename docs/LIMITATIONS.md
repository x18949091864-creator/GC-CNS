
# Scope and Limitations

## Predictive performance

GC-CNS reduces the mean formation energy prediction error
of AtomNet on JARVIS-DFT and MP2018 relative to the base
models and matched projection controls.

The additional benefit of genuine stoichiometric information
is less conclusive for ALIGNN. GC-CNS and RMS-CNS achieve
comparable formation energy MAE on JARVIS-DFT, whereas
RMS-CNS provides lower balanced energy-difference errors.

The results indicate that the effectiveness of auxiliary
supervision depends on the backbone, loss formulation,
and prediction objective.

## Applicability to other properties

The physical motivation of CNS relies on the cancellation
of linear elemental reference-energy shifts in
stoichiometrically balanced combinations.

The auxiliary supervision does not consistently improve
bandgap prediction. For total energy prediction, a reduction
in MAE does not necessarily imply a reduction in RMSE.

The results therefore do not establish universal improvements
across crystal properties.

## Gradient calibration and statistical interpretation

Gradient calibration matches auxiliary gradient scales at
fixed reference states rather than throughout training.

The selected auxiliary weights are not claimed to be optimal
across different training protocols or backbone architectures.

Composition-cluster bootstrap intervals characterize
test-sample uncertainty conditional on the trained models.
Seed-level comparisons characterize training variability
under the specified experimental and calibration settings.

Neither analysis simultaneously accounts for both sources
of uncertainty.

Removing potentially duplicated structures can affect the
relative performance of closely competing methods.

## Stoichiometrically balanced energy differences

The energy-difference evaluation uses fixed competing-phase
mixtures selected from DFT reference energies.

These comparisons do not constitute a complete reconstruction
of predicted convex hulls or an evaluation of phase stability.

A finite set of balanced combinations observes only part of
the stoichiometric null space. Consequently, reducing projected
residual errors does not necessarily reduce every balanced
energy-difference error.

## Methodological scope

The orthogonal projection underlying CNS is related to
conservation-resolved error decomposition (CRED).

CNS incorporates projected residuals into the training
objective and investigates their contribution through matched
projection controls and alternative residual loss formulations.

The framework does not introduce a new orthogonal projection
theory or establish the universal superiority of a particular
auxiliary loss.

## Reproducibility scope

The reported results apply to the specified dataset versions,
sample splits, experimental configurations, and evaluation
protocols.

The primary formation energy comparisons use checkpoints
selected according to validation performance.

Final-epoch prediction files are unavailable for some
JARVIS-DFT configurations. Unavailable evaluation results
are left unreported.

Core numerical verification and prediction-level reproduction
are distinct from complete independent end-to-end retraining.
Exact training reproduction requires the specified upstream
software, datasets, runtime environments, and calibration inputs.

The [Zenodo research dataset](https://doi.org/10.5281/zenodo.25220654) includes the 72 core formation energy Best predictions. The complete historical prediction set and calibration checkpoints are separate inputs. See [result and reference assets](RESULT_ASSETS.md) for availability.

Further details are available in
[Software Verification and Reproducibility](../PUBLIC_RELEASE_REPORT.md).
