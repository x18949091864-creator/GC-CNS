# Running the V2 package

Run these commands from the extracted V2 source directory. If running elsewhere, put
**--root /path/to/GC-CNS-Public-v2** before the subcommand. Use separate Linux
environments for AtomNet and ALIGNN.

## Core algorithm reproduction

    python -m pip install .
    python -m unittest discover -s tests -v
    python examples/minimal_cpu.py

The numerical kernels and the 18 original tests are preserved.

## Archived-result verification

    python -m gc_cns.cli paper
    python -m gc_cns.replay config-check

The first command verifies decision rules against the archived tables. The second verifies the normalized
recipes against the 102 registry records, including units, number of epochs and parameter-update counts.

## Prediction-level result reproduction

Full historical replay uses the separate 184-file result asset package. Its member names, model identities
and SHA-256 fingerprints are in **results/PREDICTION_INDEX.json**. For the public Zenodo subset and full archive
availability, see [RESULT_ASSETS](RESULT_ASSETS.md).

    python -m gc_cns.replay results --assets /data/GC-CNS-Public-v2-Result-Assets \
        --balance /data/GC-CNS-Public-v2-Result-Assets/mechanism/CNS8C1_COMBINATION_MANIFEST.jsonl \
        --output derived/prediction_replay.json

Use **--campaign jarvis-bandgap** or any other campaign listed by **results --help** to run one campaign.
The score is recomputed from the original prediction files. Frozen thresholds are read from the gate
table. Numerical deltas from the archived rounded metrics are recorded. Confidence intervals measure
conditional sample uncertainty. Last is evaluated only where the paired prediction files exist.

## End-to-end experimental reproduction

Acquire the pinned upstream files and install the relevant backbone stack.

    python -m gc_cns.replay upstream atomnet --output upstream/atomnet
    python -m gc_cns.replay upstream alignn --output upstream/alignn

Use **--archive /path/to/archive.zip** to acquire from a local copy or **--verify-only** to recheck an
extracted upstream tree. The downloader verifies executable sources, descriptors and original licence
bytes before importing any upstream module.

AtomNet's Linux stack uses Python 3.11, PyTorch 2.1.2, PyG 2.6.1 and torch-scatter 2.1.2 for the chosen
Torch ABI. ALIGNN's uses Python 3.10, PyTorch 2.2.1, DGL 2.1.0, torchdata 0.7.1 and
Pydantic Settings 2.2.1. Starting requirements are in **requirements/**. Install the matching
torch-scatter wheel from the [PyG wheels](https://data.pyg.org/whl/) repository or the matching
[DGL wheel](https://www.dgl.ai/pages/start.html) in the appropriate environment. A CUDA-enabled DGL
wheel can need its own environment's library directories even for the CPU smoke. In an activated
ALIGNN environment, run **source scripts/enable_alignn_wheel_libs.sh** if the runtime does not already
load those paths. The validation used separate preinstalled environments, an isolated V2 package install,
and no historical Python source on the import path.

Use synthetic graphs to run the small CPU-only engineering validation.

    python -m gc_cns.replay smoke jarvis-formation --upstream upstream/atomnet --output derived/smoke-atomnet
    python -m gc_cns.replay smoke alignn-formation --upstream upstream/alignn --output derived/smoke-alignn

Build the exact ordered splits from a user-supplied official archive. The default preparation includes
train and validation. Add **--split train validation test** for an independently prepared inference
cache. The training command opens train and validation only.

    python -m gc_cns.replay prepare jarvis-formation --upstream upstream/atomnet \
        --archive /data/jdft_3d-8-18-2021.json.zip --output derived/jarvis-formation

Run paired arms with their frozen sampler checks. Angle-bracketed arguments below are placeholders for
files or SHA256 values supplied by the replay operator. These are full-run examples. The long runs were
not executed during V2 validation. Use Linux with sufficient RAM for **--preload** on a full graph cache.

    python -m gc_cns.replay train jarvis-formation --arm F3 --seed 204 --device cuda:0 \
        --upstream upstream/atomnet --cache derived/jarvis-formation --output derived/F3-seed204 \
        --preload

The loader checks each epoch against the research sampler hashes bundled in **configs/SAMPLER_REFERENCE.json**,
except the historical F0 arm, which was not strictly paired. Use **--initial FILE SHA256** and, when
available, **--orders FILE SHA256** to start from certified external artifacts. **--fresh-order** records
a new run with no claim on archived order. Use **--stop-file PATH** for an epoch-boundary pause, then
**--resume FILE SHA256** with the same output directory and recipe. Validation selects the earliest
minimum MAE. AtomNet optimizes MAE. ALIGNN optimizes native MSE with its own AdamW parameter groups
and OneCycleLR warmup. The package only publishes a Last checkpoint after the requested final epoch.

Frozen calibration requires exact reference checkpoint bytes in the location named by the independent
plan. For example, place the five CNS6B checkpoint files at **references/jarvis-formation/seed204.pt**
through **seed208.pt**. The byte hashes are in **configs/calibration_plans/**. The same references
are used under the **jarvis-rms** plan using that plan's key.

    python -m gc_cns.replay calibrate jarvis-formation --arm F3 --upstream upstream/atomnet \
        --cache derived/jarvis-formation --references references --device cuda:0 \
        --output derived/calibration.json

Training recipes retain the archived calibrated weights. A newly computed calibration receipt is reported
separately. The command has no dependency on a historical receipt path or a private GPU lock.

After preparing the test graph cache, inference writes an NPZ with sample identity, elemental fractions,
predictions, true values and residuals.

    python -m gc_cns.replay evaluate jarvis-formation --arm F3 --seed 204 \
        --upstream upstream/atomnet --cache derived/jarvis-formation-test --device cuda:0 \
        --checkpoint derived/F3-seed204/best.pt <sha256> --role best --split test \
        --output derived/F3-seed204-test.npz

For historical AtomRef inference supply the frozen FP64 coefficients using **--atomref-coefficients FILE SHA256**
when the checkpoint does not include them. Never derive AtomRef coefficients from validation or test
targets. Historical assets, configuration nuances, and missing files are listed in the audits.
