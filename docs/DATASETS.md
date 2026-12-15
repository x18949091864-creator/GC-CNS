# Frozen data identities

| Dataset | Archive / version | Train / validation / official test | Targets |
|---|---|---|---|
| JARVIS-DFT | jdft_3d-8-18-2021.json.zip, dft_3d_2021, Figshare file 29204826 | 44574 / 5570 / 5569 | formation_energy_peratom and optb88vdw_total_energy in eV/atom, optb88vdw_bandgap in eV |
| MP2018 | MEGNet megnet.json.zip, Figshare file 26724977 | 55393 / 6923 / 6923 | e_form in eV/atom, gap pbe in eV |

Download independently from [JARVIS-DFT](https://figshare.com/articles/dataset/jdft_3d-7-7-2018_json/6815699) or [MEGNet Materials Project data](https://doi.org/10.6084/m9.figshare.14177630). The accepted archive SHA256 and member name are in gc_cns/datasets.py. The CSVs in data/ use the original raw index and verify the sample ID. JARVIS follows the archived seed-123 graph-retained split. The standard view includes all retained test rows, with fixed confirmed-only and conservative masks in the same CSV. MP uses native seed-123 split and verified graph ordering. Test identities are separate from test labels. Bandgap zero is a valid label and negative predictions remain signed.

The V2 pipeline accepts an existing archive using **--archive** or retrieves the pinned Figshare file with **--download-to**. It rebuilds native PBC crystal graphs, stores positions, descriptors, edges and targets, and binds each graph shard to its SHA256 and split row identity. Default preparation excludes the test split. The optional train/validation limit is for engineering checks.

    python -m gc_cns.replay prepare jarvis-formation --archive /path/to/jdft_3d-8-18-2021.json.zip --upstream upstream/atomnet --output derived/jarvis-train-validation

Use a separate explicit **--split test** invocation only for test scoring. The command generates an ordered target sidecar. AtomNet and ALIGNN use their native periodic geometry and graph caches from external workflows. The historical filter and graph-identity evidence remain the comparison authority. No raw structures, label exports or checkpoint binaries ship in this candidate.
