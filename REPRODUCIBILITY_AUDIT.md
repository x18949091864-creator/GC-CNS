# Reproducibility audit

The portable projection, L1 and RMS losses, reference gradient norm, historical calibration arithmetic and reference bootstrap body are sourced function-by-function from the frozen files. The visible namespace changes are isolated in SOURCE_MAP.json. The output of the portable paper command was verified against 14 frozen gates. Archive-label alignment and one synthetic CPU optimizer update were checked independently.

The backbone adapter boundary stays external. A new checkout cannot recreate historical queue authorizations, dataset/geometry caches, original environment, model checkpoints or runtime receipts from this package alone. The registry and CLI plan preserve the exact experiment setup and identify corresponding historical sources. Full backbone training, formal inference and device equivalence were outside the scope of this engineering check.
