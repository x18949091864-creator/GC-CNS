# V3 operations

The V2 shell examples still apply. The extensions below preserve the historical
prediction ingestion and scientific decision rules.

## Fixed historical inputs

Extract the separate **GC-CNS-Calibration-Assets.tar.gz** archive. Pass its
**GC-CNS-Calibration-Assets** directory to **--references**. A content-addressed
manifest maps each of the seven frozen plan paths to an original checkpoint.
The runner checks that the alias SHA256 equals the frozen plan SHA256 before
model loading and verifies the object bytes again.

    python -m gc_cns.replay calibrate jarvis-formation --arm F3 \
        --upstream upstream/atomnet --cache derived/jarvis-formation \
        --references /data/GC-CNS-Calibration-Assets --device cuda:0 \
        --output derived/f3-calibration.json

For **--initial FILE SHA256**, select a supplemental **initial** entry and use
the corresponding relative path in **objects**. The manifest records the
separate sampler RNG and fingerprints when they were archived. The full
permutations are indexed and remain external. The historical AtomRef CSV is
accepted directly by **evaluate --atomref-coefficients FILE SHA256**.
The calibration archive is separate from the public Zenodo deposit. See [asset availability](RESULT_ASSETS.md).

## Statistics for a new paired comparison

Run **evaluate** once per arm, seed and checkpoint role on the same split.
Pass those NPZ files directly to **summarize**.

    python -m gc_cns.replay summarize \
        --control derived/F0-204-best.npz derived/F0-205-best.npz \
        --candidate derived/F3-204-best.npz derived/F3-205-best.npz \
        --output derived/new-paired-summary.json

Supply at least two matching seeds per side. The command aligns archive IDs and
checks target values, reduced compositions, the evaluation view, units, and
checkpoint role. It computes per-seed MAE and RMSE, means, sample SDs, paired
deltas and win counts. Composition clusters are resampled jointly across the
arms and models. The 95% percentile intervals condition on the supplied
seeds. RMSE uses the mean of the seedwise RMSEs in each draw. A zero control
denominator has no relative interval. Use **--view confirmed_only** or
**--view conservative** for a prediction file from a frozen test split.
The **results** command remains the pathway for the 184 archived predictions
and the 14 paper decision rules.

## Checkpoint integrity

New checkpoints carry an explicit **initial**, **recovery**, **best**, or
**last** role. Best is selected using the earliest minimum validation MAE.
Last must be at the recipe's final epoch. The evaluation command checks the
checkpoint hash, role and recipe identity. Known historical hashes retain
their attested roles from the archived prediction index. For another legacy
file, **--trust-legacy-role** records the caller's attestation in using that
file. It cannot override a conflicting known hash or grant a V3 recovery
checkpoint an inference role.

V3 recovery checks the training and validation graph cache manifests and their
source metadata as well as the recipe, sampler, starting-file hash and device
type. Resume from V3 recovery files generated with those same inputs. A legacy
recovery file lacks the validation binding and cannot serve as a V3 recovery
file.
