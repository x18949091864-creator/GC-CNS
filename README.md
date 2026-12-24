# GC-CNS

[![Zenodo v1.1.0 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25593546.svg)](https://doi.org/10.5281/zenodo.25593546)

**Stoichiometric null-space auxiliary supervision: A projection-based approach to crystal formation energy prediction**

Huaijuan Zang, Jiawei Xu*, Jing Jin, Jiajia Xu

This repository contains the implementation and reproducibility materials for stoichiometric null-space auxiliary supervision (CNS), a training framework that incorporates element-balanced residual information into crystal property prediction.

GC-CNS is the gradient-calibrated mean absolute projected residual implementation of CNS. The framework requires no additional reaction labels, introduces no trainable parameters, and leaves backbone inference unchanged.

## Method overview

Given a batch of crystal structures, CNS constructs a composition matrix C from their elemental atomic fractions. An orthogonal projection onto the null space of the transpose of C removes the linear composition-dependent component of the prediction residuals.

The projected residual is computed using a thin, double-precision singular value decomposition (SVD):

$$
e=\hat{y}-y,\qquad z=e-Q(Q^{\mathsf T}e).
$$

GC-CNS defines the auxiliary loss as

$$
\mathcal{L}_{C}=\frac{\lVert z\rVert_1}{B},
$$

where B is the actual batch size. The joint training objective is

$$
\mathcal{L}=\mathcal{L}_{\mathrm{base}}+\lambda_C\mathcal{L}_C.
$$

The auxiliary weight is determined by gradient-scale calibration at fixed reference states. RMS-CNS replaces the mean absolute projected residual with its root mean square:

$$
\mathcal{L}_{\mathrm{RMS}}=\frac{\lVert z\rVert_2}{\sqrt{B}}.
$$

The implementation also provides rank-matched random projection and composition-shuffled controls for evaluating the contribution of genuine stoichiometric relationships.

The mathematical formulation and its relationship to elemental reference-energy shifts are described in [METHOD](docs/METHOD.md).

## Repository structure

| Directory | Description |
|---|---|
| `gc_cns/` | Composition processing, projection losses, gradient calibration, scoring and command-line interfaces |
| `configs/` | Experimental configurations and input integrity information |
| `data/` | Dataset indices, sample identities and evaluation masks |
| `docs/` | Mathematical formulation, dataset descriptions and reproduction instructions |
| `env/` | Runtime environment specifications |
| `examples/` | Minimal examples for integrating CNS into existing models |
| `requirements/` | Software dependencies |
| `results/reference/` | Reference experimental results and statistical summaries |
| `reproducibility/v1.1.0/` | Reproduction scripts and protocols for the Zenodo v1.1.0 archive |
| `scripts/` | Data processing, training and evaluation scripts |
| `tests/` | Numerical and interface tests |
| `THIRD_PARTY_LICENSES/` | Upstream software license notices |

## Datasets

The experiments use fixed versions of JARVIS-DFT 2021 and the 2018 Materials Project dataset distributed through MEGNet (MP2018).

| Dataset | Training | Validation | Test | Prediction targets |
|---|---:|---:|---:|---|
| JARVIS-DFT 2021 | 44,574 | 5,570 | 5,569 | Formation energy, total energy, OPT bandgap |
| MP2018 | 55,393 | 6,923 | 6,923 | Formation energy, PBE bandgap |

### Original data sources

- JARVIS-DFT 2021: [Dataset DOI](https://doi.org/10.6084/m9.figshare.6815699.v8) · [Data archive](https://figshare.com/ndownloader/files/29204826)
- MEGNET-CFID (MP2018): [Dataset DOI](https://doi.org/10.6084/m9.figshare.14177630.v1) · [Data archive](https://figshare.com/ndownloader/files/26724977)

The original crystal structure datasets and property labels are obtained from their respective data sources rather than redistributed in this repository.

Dataset split indices, sample identities and evaluation masks are provided in [data/](data/). Formation and total energies are expressed in eV/atom, and bandgaps are expressed in eV.

The preparation pipeline verifies archive SHA-256 checksums and aligns records with the prescribed dataset indices. See [DATASETS](docs/DATASETS.md) for target definitions, dataset preparation and evaluation protocols.

## Backbone models

CNS is a training-time auxiliary supervision framework rather than a replacement graph neural network architecture.

AtomNet is used for the JARVIS-DFT and MP2018 prediction tasks. ALIGNN is used for an additional JARVIS-DFT formation energy comparison.

| Backbone | Original repository | Pinned revision |
|---|---|---|
| AtomNet | [JieCoa/AtomNet](https://github.com/JieCoa/AtomNet) | [aa274b88a04c7071554a6aaf4b3b72fac0edb630](https://github.com/JieCoa/AtomNet/tree/aa274b88a04c7071554a6aaf4b3b72fac0edb630) |
| ALIGNN | [usnistgov/alignn](https://github.com/usnistgov/alignn) | [f2366daa3413d28a825b46e34d001b5549b05a40](https://github.com/usnistgov/alignn/tree/f2366daa3413d28a825b46e34d001b5549b05a40) |

## Installation

Clone the repository:

```bash
git clone https://github.com/x18949091864-creator/GC-CNS.git
cd GC-CNS
```

Install the core package and acquire the required upstream implementations:

```bash
python -m pip install .

python -m gc_cns.replay upstream atomnet --output upstream/atomnet

python -m gc_cns.replay upstream alignn --output upstream/alignn
```

The upstream acquisition commands download the specified source revisions and verify their SHA-256 checksums against [UPSTREAM_LOCK.json](configs/UPSTREAM_LOCK.json).

Separate runtime environments are recommended for AtomNet and ALIGNN. See [environment specifications](env/README.md) and the [command guide](docs/V2_QUICKSTART.md).

## Data preparation

Run the following commands in the corresponding backbone environments.

### AtomNet

```bash
python -m gc_cns.replay prepare jarvis-formation --upstream upstream/atomnet --download-to derived/raw/jdft_3d-8-18-2021.json.zip --output derived/jarvis-formation

python -m gc_cns.replay prepare mp2018-formation --upstream upstream/atomnet --download-to derived/raw/megnet.json.zip --output derived/mp2018-formation
```

### ALIGNN

The downloaded JARVIS-DFT archive can be reused.

```bash
python -m gc_cns.replay prepare alignn-formation --upstream upstream/alignn --archive derived/raw/jdft_3d-8-18-2021.json.zip --output derived/alignn-formation
```

If a dataset archive is already available locally, replace `--download-to` with `--archive` and provide its path.

Test graph caches can be prepared separately using `--split test` and a distinct output directory.

Additional task-specific commands are available in the [command guide](docs/V2_QUICKSTART.md) and [reproduction instructions](docs/V3_OPERATIONS.md).

## Reproduction quick start

### Core numerical tests

```bash
python examples/minimal_cpu.py

python -m unittest discover -s tests -v
```

### Reference result verification

```bash
python -m gc_cns.cli paper

python -m gc_cns.replay config-check
```

### Experimental reproduction

The command-line interface provides the following workflows:

| Command | Purpose |
|---|---|
| `upstream` | Acquire the specified backbone implementations |
| `prepare` | Prepare datasets and graph representations |
| `calibrate` | Determine auxiliary loss weights from reference gradients |
| `train` | Train the selected backbone and supervision method |
| `evaluate` | Generate predictions from model checkpoints |
| `summarize` | Compute metrics from prediction files |
| `results` | Reproduce numerical results using prediction assets |
| `smoke` | Run small CPU or CUDA verification examples |

The detailed arguments, checkpoint requirements and experimental configurations are described in [reproduction instructions](docs/V3_OPERATIONS.md).

Prediction-level reproduction requires the corresponding research data package. End-to-end training reproduction additionally requires the specified upstream software, datasets, runtime environments and calibration inputs.

## Integration with existing models

The CNS auxiliary loss can be integrated into existing training pipelines without modifying the backbone architecture.

Use `gc_cns.basis(C)` to construct the retained composition-space basis and `gc_cns.auxiliary_loss(prediction, target, Q)` to compute the projected residual loss.

The rows of the composition matrix must correspond to the same sample order as the predictions and reference targets. The auxiliary loss is combined with the original supervised objective using a fixed calibrated weight before backpropagation.

Batches with full numerical row rank contribute zero projected residual and auxiliary gradient.

The rank-matched random projection, composition-shuffled controls and RMS-CNS variant use the same projection framework.

## Reference results

### Formation energy prediction

Mean test MAE across five random seeds for AtomNet and three random seeds for ALIGNN:

| Dataset / Backbone | Base | GC-CNS | Relative reduction |
|---|---:|---:|---:|
| JARVIS-DFT / AtomNet | 25.094 | 24.323 | 3.07% |
| MP2018 / AtomNet | 16.228 | 15.419 | 4.99% |
| JARVIS-DFT / ALIGNN | 33.974 | 33.554 | 1.24% |

All MAE values are expressed in meV/atom.

For AtomNet, GC-CNS reduces mean formation energy MAE relative to the rank-matched random projection and composition-shuffled controls on both datasets. The additional benefit over these projection controls is less clear for ALIGNN.

### Energy-difference prediction

| Dataset / Backbone | Base | GC-CNS | Relative reduction |
|---|---:|---:|---:|
| JARVIS-DFT / AtomNet | 35.273 | 33.794 | 4.19% |
| MP2018 / AtomNet | 20.239 | 19.425 | 4.02% |

Values represent MAE in meV/atom for fixed stoichiometrically balanced energy differences.

RMS-CNS achieves a formation energy MAE comparable to GC-CNS on JARVIS-DFT, with a lower balanced energy-difference MAE. The results indicate that pointwise prediction error, projected residual error and balanced energy-difference error are distinct evaluation objectives.

Additional experimental results and statistical summaries are provided in [results/reference/](results/reference/).

## Research data and reproducibility materials

Download `GC-CNS_Research_Data_v1.1.0.zip` and its data dictionary from the [Zenodo v1.1.0 release](https://doi.org/10.5281/zenodo.25593546). The [concept DOI](https://doi.org/10.5281/zenodo.25220653) links to all versions.

### v1.1.0 reproducibility materials

The [Zenodo v1.1.0 release](https://doi.org/10.5281/zenodo.25593546) adds H3 expanded-candidate-pool convex-hull evaluation on held-out test structures, five MP2018 RMS-CNS seeds, and direct balanced-contrast supervision (DBCS) on JARVIS-DFT and MP2018. It also adds retrospective unseen reduced-formula and unseen exact chemical-system analyses, paired-seed hull intervals, and updated mathematical checks and figure scripts.

See the [v1.1.0 replay instructions](reproducibility/v1.1.0/README.md) and [changelog](reproducibility/v1.1.0/CHANGELOG_v1.1.0.md). Numerical reproduction uses saved predictions and needs no retraining. Model checkpoints are not included. Inference and training require the relevant external assets and pinned backbone environments.

### v1.0.0 archive

The [Zenodo research dataset v1.0.0](https://doi.org/10.5281/zenodo.25220654) was published on 15 December 2026.
It includes 72 original Best-checkpoint prediction files for the core formation energy runs,
structure-level DFT reference values, split identities, gradient calibration records, fixed
stoichiometric contrasts, exact rank calculations and numerical verification scripts.
The dataset's file-level license information identifies the applicable terms and source attribution.

The repository's prediction index covers 184 historical prediction files. The complete 184-file
replay archive and the calibration checkpoint archive are separate assets and are unavailable
from the Zenodo record. See [result and reference assets](docs/RESULT_ASSETS.md) for the scope
of each package and the requirements for exact reproduction.

## Scope and limitations

The reported results concern the specified datasets, training protocols and evaluation settings. The benefits of CNS depend on the backbone, auxiliary loss formulation and prediction objective.

Fixed stoichiometrically balanced energy differences do not constitute a complete evaluation of predicted convex hulls or phase stability. Gradient calibration matches auxiliary gradient scales at the selected reference states rather than throughout training.

Seed-level statistical comparisons are descriptive for the specified training and calibration settings. The RMS-CNS analysis provides an additional comparison of projected residual loss formulations.

Core numerical checks and reference result reproduction are distinguished from complete end-to-end retraining. Further details on reproduction requirements are provided in the repository documentation.

## Citation

If you use this software or its associated research materials, please cite:

Huaijuan Zang, Jiawei Xu, Jing Jin, and Jiajia Xu. *Stoichiometric null-space auxiliary supervision: A projection-based approach to crystal formation energy prediction*. Manuscript, 2026.

Citation metadata are provided in [CITATION.cff](CITATION.cff).

Cite the [Zenodo v1.1.0 release](https://doi.org/10.5281/zenodo.25593546) (DOI `10.5281/zenodo.25593546`) when using the v1.1.0 research data or reproducibility materials.

Please also cite the original datasets and backbone implementations according to their respective citation requirements.

## License

The original GC-CNS software contributions are distributed under the [MIT License](LICENSE).

Third-party software remains subject to its original license and copyright notices. See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES/).

The software license does not replace the applicable licenses or attribution requirements of third-party datasets.

## Acknowledgments

This work was supported by the Industry-University Cooperation Collaborative Education Project of the Ministry of Education (Grant No. 250603873093026) and the Key Program of the National Natural Science Foundation of China (Grant No. 62636013).

The authors acknowledge the High-Performance Computing Platform of Hefei University of Technology for providing computational resources.

## Contact

Jiawei Xu (Corresponding author)

School of Computer Science and Information Engineering, Hefei University of Technology, Hefei, Anhui, China.

Email: xujiawei@mail.hfut.edu.cn
