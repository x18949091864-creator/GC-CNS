"""Adapters to pinned upstream models. One backbone configuration per process."""
from functools import lru_cache
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

from .composition import composition


def local_import(name, root):
    root = Path(root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod = importlib.import_module(name)
    if not Path(mod.__file__).resolve().is_relative_to(root):
        raise ImportError(f"{name} resolved outside the verified upstream tree: {mod.__file__}")
    return mod


@lru_cache(maxsize=4)
def descriptor(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Backbone:
    def __init__(self, name, dataset, task, root):
        self.name = name
        self.dataset = dataset
        self.task = task
        self.root = Path(root)
        self.electronegativity = task != "bandgap"

    def graph(self, atoms_dict, y):
        from jarvis.core.atoms import Atoms
        from jarvis.core.specie import get_node_attributes

        atoms = Atoms.from_dict(atoms_dict)
        z = np.array([int(get_node_attributes(el, atom_features="atomic_number")[0])
                      for el in atoms.elements])
        target = torch.tensor(float(y), dtype=torch.float32)
        if self.name == "alignn":
            module = local_import("alignn.graphs", self.root)
            g, lg = module.Graph.atom_dgl_multigraph(
                atoms, cutoff=8., max_neighbors=12, atom_features="cgcnn",
                neighbor_strategy="k-nearest", compute_line_graph=True, use_canonize=True,
                cutoff_extra=3., dtype="float32")
            lat = torch.tensor(atoms.lattice_mat, dtype=torch.float32)
            if (g.num_nodes() != len(z) or not g.num_edges() or not lg.num_edges()
                    or g.ndata["atom_features"].shape != (len(z), 92)
                    or not torch.equal(g.edata["r"], lg.ndata["r"])
                    or not all(x.isfinite().all() for x in
                               (lat, g.ndata["atom_features"], g.edata["r"], lg.edata["h"]))
                    or lg.edata["h"].abs().max() > 1):
                raise ValueError("Invalid ALIGNN graph or line-graph identity")
            return (g, lg, lat, target), composition(z)

        from torch_geometric.data import Batch, Data
        atom_root = self.root / "AtomNet"
        table = atom_root / "dataset/json/atom_features(116d)_update01.json"
        x = torch.tensor(np.array([descriptor(table)[str(x)] for x in z], dtype=np.float64))
        g = Data(x=x, y=target, pos=torch.tensor(atoms.cart_coords, dtype=torch.float32),
                 cell=torch.tensor(atoms.lattice.matrix, dtype=torch.float32).unsqueeze(0),
                 natoms=torch.tensor([len(z)]), pbc=torch.tensor([[True, True, True]]))
        utils = local_import("dataset.utils", atom_root)
        edges, _, _, vectors = utils.radius_graph_pbc(Batch.from_data_list([g]), 5., None)
        g.edge_index = edges
        g.cart_dist = torch.norm(vectors, p=2, dim=-1)
        g.cart_dir = torch.nn.functional.normalize(vectors, p=2, dim=-1)
        if not edges.shape[1] or g.x.shape != (len(z), 116) or not all(
                value.isfinite().all() for value in (g.x, g.pos, g.cell, g.cart_dist, g.cart_dir)):
            raise ValueError("Missing edges, features or finite data in a frozen AtomNet graph")
        if self.electronegativity:
            eneg = descriptor(atom_root / "dataset/json/electronegativity(sanderson).json")
            a, b = edges.numpy()
            differences = [abs(eneg[z[i] - 1] - eneg[z[j] - 1]) for i, j in zip(a, b)]
            g.eneg = torch.tensor(differences, dtype=torch.float32).unsqueeze(-1)
        del g.pbc
        return g, composition(z)

    def collate(self, samples):
        return collate(samples, self.name)

    def model(self, device):
        if self.name == "alignn":
            upstream = local_import("alignn.models.alignn", self.root)
            model = upstream.ALIGNN(upstream.ALIGNNConfig(
                name="alignn", alignn_layers=4, gcn_layers=4, atom_input_features=92,
                edge_input_features=80, triplet_input_features=40, embedding_features=64,
                hidden_features=256, output_features=1, link="identity", classification=False,
                extra_features=0))
        else:
            from torch_geometric.graphgym.config import cfg, set_cfg
            set_cfg(cfg)
            settings = dict(usePolynomial=3, useElectronegativity=self.electronegativity,
                            normalized_Polynomial=False, normalizedElectronegativity=False,
                            onlyAtomFeaUpdate=False, NormLayer="LN", radius=5., invariant=False,
                            newEnvelope=True, disableUpdateEdge=True, limitedUpdateEdge=2,
                            envelope_type="cubic" if self.task == "bandgap" else "simply",
                            eneg_type="newRBF" if self.electronegativity and self.dataset == "jarvis" else None)
            for key, value in settings.items():
                setattr(cfg, key, value)
            upstream = local_import("models.atomnet", self.root / "AtomNet")
            model = upstream.AtomNet(dim_in=256, dim_rbf=64, num_layers=4, radius=5.,
                                     invariant=False, use_envelope=True,
                                     atom_init="atom_features(116d)_update01")
        return model.to(device)

    def predict(self, model, inputs, device):
        if self.name == "alignn":
            return model([x.to(device) for x in inputs]).reshape(-1)
        return model(inputs.to(device))[0].reshape(-1)

    def loss(self, pred, target):
        if self.name == "alignn":
            return torch.nn.functional.mse_loss(pred, target)
        return torch.nn.functional.l1_loss(pred, target)

    def optimizer(self, model, steps, pct_start):
        if self.name == "alignn":
            upstream = local_import("alignn.utils", self.root)
            config = SimpleNamespace(optimizer="adamw", learning_rate=.001, weight_decay=1e-5)
            opt = upstream.setup_optimizer(upstream.group_decay(model), config)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .98), weight_decay=.01)
        return opt, torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=steps,
                                                         pct_start=pct_start)


def collate(samples, name):
    graphs, fractions, ids = map(list, zip(*samples))
    if name == "alignn":
        # Identical batching to upstream StructureDataset.collate_line_graph.
        import dgl
        g, lg, lattice, target = zip(*graphs)
        inputs = (dgl.batch(g), dgl.batch(lg), torch.stack(lattice))
        y = torch.stack(target)
        if not torch.equal(inputs[0].edata["r"], inputs[1].ndata["r"]):
            raise ValueError("Line graph does not preserve batched bond order")
    else:
        from torch_geometric.data import Batch
        inputs = Batch.from_data_list(graphs)
        y = inputs.y
    return inputs, y.reshape(-1), np.asarray(fractions), ids
