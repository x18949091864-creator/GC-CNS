# V2 test report

This is the archived V2 test scope. See [the technical closeout](PUBLIC_RELEASE_REPORT.md) for the V3 tests and CUDA receipts.

## Acceptance results

| Check | Result |
|---|---|
| Installed core from an independently built wheel | PASS on Linux in separate AtomNet and ALIGNN install directories. |
| Original unit tests and minimal CPU example | 18/18 tests passed. The optimizer example completed. |
| Pinned upstream acquisition and import | PASS for both GitHub commit downloads and both archived local ZIPs. |
| AtomNet actual native model adapter | PASS. 2,508,033 parameters. Two Baseline and two chemical optimizer steps on a small CPU fixture. |
| ALIGNN actual native model adapter | PASS. 4,026,753 parameters. Two Baseline and two chemical optimizer steps on a small CPU fixture. |
| Loss backward passes | PASS for baseline, Chemical, Random, Shuffled, RMS-CNS and AtomRef paths using both backbone outputs. The fixture training batch had projection rank 3. |
| Fixed reference gradient calibration | PASS on engineering fixtures. AtomNet used rank-3 references and ALIGNN used a fixed rank-1 calibration fixture. Neither run updated the reference. |
| Checkpoint | PASS on CPU. Saved after the first update, resumed to the expected epoch and count, selected the earliest lowest synthetic validation MAE, and reloaded Best for inference. |
| Archive to verified graph shard | PASS on the two JARVIS training identities for both backbones and two MP training identities for AtomNet. The MP sample with exactly zero bandgap was retained. |
| Formal configuration and sampler generation | 102/102 registry rows parsed. 8,400/8,400 archived epoch fingerprints matched on CPU. |
| Archived prediction-level reproduction | 184/184 prediction files authenticated. 14/14 formal judgments and win counts reproduced. |

The isolated Linux installs used AtomNet Python 3.11.18 with torch 2.1.2 and PyG 2.6.1, and ALIGNN
Python 3.10.22 with torch 2.2.1 and DGL 2.1.0. The underlying binary dependencies were already installed.
An initial ALIGNN import without the environment library paths failed to load GraphBolt. The verified
ALIGNN environment and the runtime library script were used for the successful acceptance. A first
multi-rank synthetic ALIGNN calibration correctly rejected a reference gradient ratio outside the
frozen interval. The final smoke validates successful fixed-reference anchoring on a rank-1 fixture
and separately exercises multi-rank training and backpropagation. The guard was retained and
historical calibration weights were unchanged.

These are engineering checks. No 300-epoch official run, official checkpoint inference or original
reference GPU calibration was executed in this phase.
