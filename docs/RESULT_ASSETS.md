# Result and reference assets

## Published research data

The [Zenodo research dataset v1.0.0](https://doi.org/10.5281/zenodo.25220654) was published on 15 December 2026.
The [record](https://zenodo.org/records/25220654) provides 72 original Best-checkpoint formation energy
prediction files, split information, DFT reference values, fixed balanced contrasts, calibration
statistics, exact ranks and numerical verification scripts. Use the verification instructions inside
the ZIP to work with the deposited data.

## Full historical replay inputs

The separately held **GC-CNS-Public-v2-Result-Assets.tar.gz** contains 184 historical prediction files
and the CNS8C1 combination manifest. Its SHA-256 is
`fc9e879f02ac50f644625f6dc5953a4742fb613e0a634096b73487b3f8edd3cb`.
The complete archive is not distributed through Zenodo. The repository's
[`results/PREDICTION_INDEX.json`](../results/PREDICTION_INDEX.json) records identities, roles and hashes
for these prediction files along with checkpoint fingerprints. The index is available independently
of the files. Complete prediction-level replay with `python -m gc_cns.replay results` requires the
separate result-asset archive.

The source repository can be used without these files for numerical tests and synthetic examples.
Obtain the raw databases from the cited sources and verify their pinned hashes. Exact calibration
requires the reference checkpoint bytes identified by [`configs/calibration_plans/`](../configs/calibration_plans/).
Exact training replay may additionally require independently supplied initialization, RNG and
batch-order assets. The [experiment registry](../EXPERIMENT_REGISTRY.csv) records the 102 historical
Best checkpoint identities. Original checkpoints and complete graph caches are external to both the
source package and public Zenodo deposit.
