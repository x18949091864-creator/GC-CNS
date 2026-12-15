# Tested Linux environments

The historical environments were Linux x86-64. AtomNet used Python 3.11,
PyTorch 2.1.2, PyG 2.6.1 and torch-scatter 2.1.2+pt21cu121.
ALIGNN used Python 3.10, PyTorch 2.2.1, DGL 2.1.0+cu121 and
torchdata 0.7.1. The recorded driver and GPU details are in `linux-host.txt`.

The `*-conda-list.json` files retain package names, builds, platforms and channels.
The `*-conda-linux-64.explicit.txt` files record exact Conda archives and their MD5
values. The `*-pip-freeze.txt` files describe the installed software, and the
`*-pip-only.lock.txt` files list the Pip packages for each backbone.

## Recreating the environments

On Linux x86-64, create the Conda layers with the explicit lock files:

```sh
conda create -n gc-cns-atomnet --file env/atomnet-conda-linux-64.explicit.txt
conda create -n gc-cns-alignn --file env/alignn-conda-linux-64.explicit.txt
```

The ALIGNN lock includes the exact DGL cu121 archive at its public Conda URL
and retains the historical MD5. The AtomNet Torch Scatter wheel is available
from the [PyG wheel index](https://data.pyg.org/whl/torch-2.1.2%2Bcu121.html).
For an exact installation, match the expected build and checksum.

| External binary | Build | SHA-256 |
| --- | --- | --- |
| `torch_scatter-2.1.2+pt21cu121-cp311-cp311-linux_x86_64.whl` | PyTorch 2.1, CUDA 12.1, CPython 3.11, Linux x86-64 | `0fc0598119b54a8f7fa8ad96c71794647652dac8fd3a863dcb16ca65909d8dbd` |
| `dgl-2.1.0.cu121-py310_0.tar.bz2` | DGL 2.1.0, CUDA 12.1, CPython 3.10, Conda linux-64, build `py310_0` | `fd6c64683333dd87830222f4a4117ff20c862437e4d9029bcc91c13acd147c1d` |

After creating the Conda layers, install the Pip packages in the matching
environment. For AtomNet, obtain and verify the exact wheel before installing
the Pip lock. Pip accepts the matching local wheel and lock entry together.

```sh
conda activate gc-cns-atomnet
wheel='torch_scatter-2.1.2+pt21cu121-cp311-cp311-linux_x86_64.whl'
curl -fL 'https://data.pyg.org/whl/torch-2.1.0%2Bcu121/torch_scatter-2.1.2%2Bpt21cu121-cp311-cp311-linux_x86_64.whl' -o "$wheel"
printf '%s  %s\n' 0fc0598119b54a8f7fa8ad96c71794647652dac8fd3a863dcb16ca65909d8dbd "$wheel" | sha256sum --check
python -m pip install -r env/atomnet-pip-only.lock.txt "./$wheel"
python -m pip install --no-deps .
```

```sh
conda activate gc-cns-alignn
python -m pip install -r env/alignn-pip-only.lock.txt
python -m pip install --no-deps .
source scripts/enable_alignn_wheel_libs.sh
```

The earlier engineering tests used the recorded installed environments.
Complete fresh Linux installation and full historical training replay
require the external packages and research inputs described in
[the reproduction guide](../docs/V3_OPERATIONS.md).
