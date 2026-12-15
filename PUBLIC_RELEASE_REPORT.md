
# Software Verification and Reproducibility

This document describes the numerical verification, software
testing and reproducibility scope of the GC-CNS implementation.

## 1. Gradient calibration resources

The experimental calibration protocols use fixed reference
model states and training batches to determine auxiliary
loss weights.

The seven calibration plans contain 33 checkpoint references
corresponding to 28 unique checkpoint objects. Checkpoint
SHA-256 fingerprints were verified against the corresponding
calibration configurations.

The separately prepared calibration resource package contains
82 content-addressed objects, including reference model states,
available initialization information, random-number-generator
states and the 118 AtomRef coefficients.

All 28 reference checkpoints were successfully loaded using
the checkpoint reader during CPU verification.

Checkpoint loading was verified independently of gradient
calibration execution. Exact training-state reproduction
requires the corresponding calibration inputs and runtime
environment. Some original state information, including
the exact ALIGNN initial RNG bytes, is not included.

Model checkpoints are not distributed in the public code
repository.

See:

- `results/CALIBRATION_ASSET_INDEX.json`
- `results/asset-readback.json`

## 2. Numerical and statistical verification

The implementation provides checkpoint evaluation and
prediction-level statistical analysis through the `evaluate`,
`summarize` and `results` commands.

The evaluation procedures check sample identities, reference
labels, compositions, evaluation subsets, checkpoint roles
and random seeds before computing prediction errors.

Supported statistical outputs include:

- Mean absolute error and root mean square error.
- Sample standard deviations across random seeds.
- Seed-level performance comparisons.
- Composition-cluster paired bootstrap intervals.
- Paired prediction statistics.

All 18 core numerical tests and three interface tests passed.

The 102 experimental configuration entries were successfully
parsed. Recalculation from 184 saved prediction files reproduced
the corresponding numerical result objects.

The core numerical modules, prediction parser and experimental
configurations were also checked for consistency with the
preceding implementation.

## 3. CPU and GPU verification

Core numerical tests can be executed using:

    python examples/minimal_cpu.py
    python -m unittest discover -s tests -v

GPU verification was performed on an NVIDIA RTX 4090 for both
AtomNet and ALIGNN.

The verification included:

- Crystal graph construction.
- Baseline and CNS-assisted optimizer updates.
- Auxiliary loss backpropagation.
- Fixed reference-gradient calibration.
- Checkpoint saving and restoration.
- Checkpoint role validation.
- Model inference.

Each backbone completed two baseline and two CNS-assisted
optimizer updates on small verification fixtures.

These tests establish the functionality of the corresponding
software operations. They do not constitute complete
retraining experiments or independent measurements of
full-length prediction performance.

Runtime specifications are provided in [env/](env/).

## 4. Graph construction verification

Graph reconstruction was evaluated for three formation energy
prediction settings:

- JARVIS-DFT with AtomNet.
- MP2018 with AtomNet.
- JARVIS-DFT with ALIGNN.

The first, middle and last samples from each training,
validation and test split were selected, giving 27 graph
comparisons.

All 27 sampled graph comparisons satisfied the specified
numerical tolerances.

The comparisons covered graph features, ordered edges,
lattice information, distances, directions and reference
labels. ALIGNN comparisons additionally included line-graph
edges and angle cosines.

For MP2018, sampled test reference labels were compared with
the verified scoring labels because the held graph-cache
labels were placeholders.

The AtomNet preparation implementation uses the lattice
accessor employed by the original graph builder to maintain
consistent geometric representations.

Sample identities were separately compared across the
complete split orders.

The graph verification is based on deterministic sampling.
A complete numerical comparison of every graph representation
was outside the scope of these tests.

Detailed numerical records are provided in
`results/graph-*.json`.

## 5. Reproduction scope

The repository provides the core CNS implementation,
experimental configurations, data preparation procedures,
training interfaces and numerical analysis tools.

Prediction-level reproduction requires the corresponding
structure-level predictions and reference data.

Complete end-to-end training reproduction additionally
requires the specified upstream software, dataset versions,
runtime environments and reference calibration inputs.

The numerical verification described above is distinct from
a complete independent repetition of all formal training runs.

## 6. Associated research data

The [Zenodo research dataset v1.0.0](https://doi.org/10.5281/zenodo.25220654) was published on 15 December 2026.
It contains 72 original Best-checkpoint predictions for the core formation energy runs,
dataset splits, reference values, gradient calibration records, fixed stoichiometric
contrasts, exact rank calculations and numerical verification scripts.

The 184 historical prediction files cited in the earlier verification above describe
the scope of the separate result-asset archive. See [result and reference assets](docs/RESULT_ASSETS.md)
for availability and external requirements. Model checkpoints are outside the public deposit.

## 7. Documentation and licenses

Further information is available in:

- [README.md](README.md)
- [Method description](docs/METHOD.md)
- [Dataset documentation](docs/DATASETS.md)
- [Reproduction instructions](docs/V3_OPERATIONS.md)
- [Software licenses](LICENSE_AUDIT.md)
- [Third-party notices](NOTICE)
- [Citation metadata](CITATION.cff)
