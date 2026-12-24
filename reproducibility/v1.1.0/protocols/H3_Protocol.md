# H3 expanded-candidate-pool convex-hull evaluation

Test targets are the H1 frozen held-out structures. Candidate membership is derived from the H2 composition and duplicate rules. We block additions connected to any original test duplicate group. Among remaining duplicate groups, train precedes validation and lowest raw index selects the representative. Test, Test plus Train, Test plus Validation and Test plus Train plus Validation share the same target IDs. The validation-only pool adds the validation representatives from the frozen maximal pool.

Run H3-A first on seed 204 Base and GC-CNS for both datasets. Replay the first 384 test phases in official order and stress batches of the largest graphs by directed edge count when available, otherwise by nodes. Keep FP32 and historical TF32 settings. The thresholds are mean absolute difference at most 1e-5 eV/atom and maximum 1e-4 eV/atom. On OOM the predeclared sequence is 128, 64 and 32, with the test prefix replayed at the new batch size. Substantive validation failures stop the controller. Its shared GPU lock binds the current RTX 4090 by UUID.

After validation replay the entire official test set independently for all 60 best checkpoints. Passing jobs retain the historical test predictions and commit new training and validation predictions atomically with receipts. A failed parity check preserves diagnostic data and stops the remaining batch. Model evaluation and inference mode are used, with no optimizer. Existing committed prediction shards are reused on restart. Full archive labels are read in a streaming pass into the H3 directory.

For each pool, independently solve DFT and per-seed model hulls using H1's fixed HiGHS tolerances and composition constraints. A target participates in its hull. Geometry alone defines endpoint coverage and whether a composition can be balanced after excluding itself. Compare all pool sizes using fixed H1 targets and fixed H1 strata for cross-pool comparisons. Cohort-specific diagnostics also report each pool's endpoint-complete multinary and nontrivial exclusion-feasible cohorts. The H1 Test result is cross-checked against the existing H1 aggregate. Stable and near-hull cutoffs are 1e-6 and 0.05 eV/atom. Strict convex-hull lowering relative to Test at 1e-7 eV/atom certifies the old weights are suboptimal in the new pool at this resolution. Returned weights are witnesses in degenerate problems.

Report all available method controls, sample SD, and descriptive paired seed Student t intervals. The comparison assumes fixed pooled phases, with shared competition across targets. Training energies are in-sample predictions and validation informed checkpoint selection. Only the test target structures are held out. No database-level independence or complete thermodynamic phase coverage is claimed.

Launch in this directory with the existing AtomNet Python. The controller records its PID, uses a separate lock and logs stages. It resumes committed shards, has finite timeouts and stops on unrecoverable failure. The final status and significance limitations are recorded by the automatic reporter.

```bash
nohup conda-prefix/envs/atomnet/bin/python -B H3_Run.py >H3_Controller.log 2>&1 </dev/null &
```
