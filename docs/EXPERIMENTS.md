# Formal experiment registry

EXPERIMENT_REGISTRY.csv identifies 102 models by campaign, arm, seed, dataset, task and the Best checkpoint SHA256. Frozen scientific config mirrors substitute symbolic paths and remove host resource identities. Verify byte identity using configs/SOURCE_PINS.json and the original freeze before executing an authentic replay.

| Campaign | Design |
|---|---|
| CNS7B JARVIS formation | F0 historical AtomNet, F1 fixed chemical, F2 fixed random, F3 calibrated chemical, F4 calibrated shuffled. Five seeds. |
| CNS9D JARVIS formation | Native ALIGNN MSE, A0 baseline, A1 chemical, A2 random, A3 shuffled. Three seeds. |
| CNS10C MP2018 formation | M0 baseline, M1 fixed chemical, M2 random, M3 calibrated chemical, M4 shuffled. Five seeds. |
| CNS15F JARVIS total energy | E0 and E1, five paired seeds. OptB88vdW total-energy target. |
| CNS16C AtomRef | F5 uses the frozen training-set-only fit. Five models paired to existing F3. |
| POST-CRED-S3 RMS-CNS | N1 RMS-CNS, five models paired to existing F3. |
| CNS17F JARVIS/MP bandgap | B0/B1, five paired seeds per database. Signed linear output and eV evaluation. |

Formal runs use 300 epochs, batch 128, the original optimizer and OneCycle schedule in each config. AtomNet uses MAE, native ALIGNN uses MSE. Selection uses the earliest minimum complete validation MAE. Best is the formal primary comparison and available Last evaluations are secondary. Formation-energy controls differ between AtomNet and ALIGNN in calibration reference, model, graph and learning-rate schedule. Cross-architecture comparisons are descriptive. See [formal gates](../results/reference/formal_gates.csv) for 10 PASS and 4 FAIL across the original comparisons.
