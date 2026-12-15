# Reproduction levels

The executable V2 implementation is described in [V2_QUICKSTART](V2_QUICKSTART.md).
The historical commands and reference interfaces below remain useful for tracing the archived campaigns.

1. Portable CPU reference. Install the core, run the synthetic optimizer step and unittest fixtures from the repository root.
2. Frozen paper results. Run **python -m gc_cns.cli paper --output main_verified.csv**. Existing outputs are preserved and the 14 gates are verified against their original rules.
3. Portable scoring. Run **python -m gc_cns.cli score evaluated_bundle.npz** with target, prediction, stable_ids, seeds and composition arrays. Predictions must already be aligned in order (control, candidate), seed and stable ID. The result is MAE/RMSE with the CNS7B composition-cluster estimator. Use the campaign-specific native evaluator for exact historical rounding, gate families, input order and sensitivity views.
4. Historical work plan. Run **python -m gc_cns.cli plan CNS9D --arm A1 --seed 204**, or **python -m gc_cns.cli plan CNS17F-MP**. The plan prints the original entrypoints and pinned config paths. For MP, the native M0 queue must finish and be certified before starting its auxiliary queue. Some queues own single-seed dispatch internally. F0 is a reused historical baseline. Start formal training and testing only in a separately authorized restored workspace, with its task-specific data, code, authorization receipts and GPU lock. Frozen host dependencies mean that these printed commands are reference commands rather than turnkey public installs.
5. Restored backbone reproduction. Acquire AtomNet and ALIGNN independently, verify input versions against SOURCE_MAP.json, NOTICE and the relevant stage configurations, and preserve the historical phase order. Historical full workflows used one RTX 4090 with project-specific storage and allocator conditions. A JARVIS formal model has 104,700 updates, and MP has 129,900. Full runs involve up to 102 models as listed in EXPERIMENT_REGISTRY.csv. Train, calibration, model selection and formal test are separately bound stages.

See [DATASETS](DATASETS.md) for data preparation and [EXPERIMENTS](EXPERIMENTS.md) for protocol differences. Large official runs were not executed for this release.
