# GC-CNS v1.1.0 reproduction

Download `GC-CNS_Research_Data_v1.1.0.zip` from the [Zenodo v1.1.0 release](https://doi.org/10.5281/zenodo.25593546). Cite DOI `10.5281/zenodo.25593546` when using this version. The historical source files document the original workflow and its surrounding assets; use the portable numeric entries below for standalone replay.

From the repository root, extract the research data archive there or set `DATA` to the absolute path of the unpacked data directory. Use Python 3 with NumPy, pandas and SciPy. Figure rendering also uses Matplotlib and Pillow. DBCS and RMS loss integration requires PyTorch.

```bash
CODE="$PWD/reproducibility/v1.1.0"
DATA="$PWD/GC-CNS_Research_Data_v1.1.0"
python "$CODE/numeric/reproduce_numeric.py" "$DATA" --output Reproduction_Results.csv
python "$CODE/numeric/reproduce_hull.py" "$DATA" MP2018 p3 --target 15
python "$CODE/rev3/source/check_math.py"

mkdir -p rev3_replay/figures
cp -r "$CODE/rev3/source" "$DATA/rev3/plot_data" rev3_replay/
python rev3_replay/source/recompute_subgroups.py "$DATA"
python rev3_replay/source/recompute_bootstrap.py "$DATA"
python rev3_replay/source/make_tables.py
python rev3_replay/source/make_hull_intervals.py
python rev3_replay/source/make_figures.py
```

H3 uses four frozen candidate pools. Training competitors have in-sample predictions, validation informed model selection, and the test targets are held out. The novelty analyses retrospectively compare the exact reduced formulas and element sets against the union of training and validation. The saved energies support numerical replay without model training or inference. Reproducing inference or training requires separately obtained weights, graphs or original datasets, and the pinned runtime.

The bundled original GC-CNS code and analysis scripts follow the repository [MIT license](../../LICENSE). The [AtomNet](../../THIRD_PARTY_LICENSES/AtomNet-MIT.txt) and [ALIGNN](../../THIRD_PARTY_LICENSES/ALIGNN-NIST.rst) notices apply to their respective upstream materials. The external data archive provides dataset-specific attribution and terms. The exact source versions are [JARVIS-DFT v8](https://doi.org/10.6084/m9.figshare.6815699.v8) and [MEGNET-CFID v1](https://doi.org/10.6084/m9.figshare.14177630.v1).
