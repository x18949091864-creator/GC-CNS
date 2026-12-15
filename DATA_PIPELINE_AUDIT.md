# Data pipeline audit

| Source | Accepted ZIP SHA256 | Frozen train / validation / official test |
|---|---|---|
| JARVIS-DFT 2021 | 03e5af365067117d97c73b83fc74b86f79cdba4cc592b346f5aa2209a24c3925 | 44,574 / 5,570 / 5,569 |
| MEGNet MP2018 | 0f5deb0beebd22131b98ab2be551b12edfed9838841e627210f564c4e83f425f | 55,393 / 6,923 / 6,923 |

**gc_cns/graph_cache.py** authenticates the ZIP, verifies the ZIP member, binds archived raw index and
sample ID, and emits hashed graph shards. The split manifest controls the public data order even when
shards are written in archive order. There is no seed-based replacement split. The command fails at
an expected but empty graph and at a missing or nonfinite frozen target. A zero bandgap is valid.
The three fixed test masks are separate evaluation views.

The raw-archive check used two JARVIS formation and two MP2018 bandgap training identities. Both JARVIS
identities were rebuilt as AtomNet graphs and as native DGL/ALIGNN line graphs. Both MP identities were
rebuilt as AtomNet graphs. One MP target was exactly zero and was retained.
An official all-row geometry and numerical parity replay against the legacy serialized caches was not run.
The new cache format has deliberately different container bytes. The asset hash verifies its own byte
integrity and the manifest verifies freezing of row identities, rather than equating cache archive bytes.

The original database files remain external. The direct Figshare URL is available as a convenience path.
The test used the provided local ZIPs, with the same required hashes as the download path.
