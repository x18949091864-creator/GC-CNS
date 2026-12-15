# Backbone adapter audit

| Model | Exact upstream commit | Execution and original documentation |
|---|---|---|
| AtomNet | aa274b88a04c7071554a6aaf4b3b72fac0edb630 | Pinned **AtomNet/models/atomnet.py**, **models/utils.py**, PBC and descriptor inputs. MIT copyright notice in **THIRD_PARTY_LICENSES**. PBC source retains its upstream attribution. |
| ALIGNN | f2366daa3413d28a825b46e34d001b5549b05a40 | Pinned **alignn/models/alignn.py**, **models/utils.py**, **graphs.py** and **utils.py**. Original NIST Terms of Use in **THIRD_PARTY_LICENSES**. |

The public commit ZIP downloads and both archived ZIP workflows passed selected-file SHA256 checks. All 17 selected files match the two historical upstream checkouts. The public integration lives in **gc_cns/backbones.py**, with objectives and loops in **gc_cns/train_replay.py**. Upstream source files are fetched at run time. Model source and upstream licenses remain unmodified.

AtomNet uses the native 116-dimensional descriptors, normalized cartesian directions, native 5 Å PBC graph and MAE. JARVIS energy uses Simply plus newRBF electronegativity, MP formation uses Simply plus scalar electronegativity, and the two bandgap configurations use Cubic without electronegativity. ALIGNN uses its native CGCNN features, DGL and line graphs, identity output and MSE, then selects by MAE. Both adapters keep the native learned readout. AtomRef changes training targets and reconstructs the prediction from FP64 elemental coefficients.

The original core L1/RMS terms and FP64 thin SVD remain unchanged. Public evaluation and checkpoint handling are documented in the command guide. GPU execution and end-to-end reproduction of the original numerical trajectories were not part of these tests.
