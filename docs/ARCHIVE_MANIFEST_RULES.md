# Archive manifests

Use **FILE_MANIFEST.sha256** to verify the extracted source release. It covers every regular release
file except itself. Compare the source ZIP to its adjacent **.zip.sha256** before extraction.

**results/PREDICTION_INDEX.json** and the pinned CNS8C1 manifest SHA256 in the scoring code apply to
the separate result-asset archive. The scorer verifies all inputs it opens. Archive verification alone
does not run a model or recalculate a result.

A V2 training recovery snapshot stores the model, epoch, optimizer, scheduler, RNG states and metrics.
The resume caller supplies its verified fingerprint. Use a trusted graph cache and trusted
checkpoint bytes. Native PyTorch graph objects require object deserialization in addition to tensor
loading.
