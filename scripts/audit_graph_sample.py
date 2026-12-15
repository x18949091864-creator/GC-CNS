"""Read-only sampled historical graph audit. This script never runs a model."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import pickle
import re

import numpy as np
import torch

from gc_cns.backbones import Backbone
from gc_cns.datasets import digest, read_split
from gc_cns.graph_cache import archive_rows
from gc_cns.prediction_replay import read_csv
from gc_cns.recipes import load_json
from gc_cns.upstream import read_lock, verify


def equal(a, b, tol=0, *, allow_reshape=False):
    aa, bb = np.asarray(a), np.asarray(b)
    if allow_reshape:
        aa, bb = aa.ravel(), bb.ravel()
    return (aa.shape == bb.shape and
            (np.array_equal(aa, bb) if not tol else np.allclose(aa, bb, atol=tol, rtol=0)))


def atomnet_fields(g, old, label):
    fields = {key: equal(g[key], old[key]) for key in ("x", "pos", "cell", "edge_index", "natoms")}
    fields["distance"] = equal(g.cart_dist, old.cart_dist, 2e-6, allow_reshape=True)
    fields["direction"] = equal(g.cart_dir, old.cart_dir, 2e-6)
    fields["electronegativity"] = equal(g.eneg, old.eneg, 2e-6, allow_reshape=True)
    fields["label"] = equal(g.y, label, allow_reshape=True)

    def images(graph):
        src, dst = graph.edge_index
        v = graph.cart_dir.double() * graph.cart_dist.reshape(-1, 1).double()
        delta = graph.pos[dst].double() - graph.pos[src].double() - v
        offset = delta @ torch.linalg.inv(graph.cell.reshape(3, 3).double())
        ijk = offset.round()
        return ijk.numpy(), float((offset-ijk).abs().max())

    a, err_a = images(g)
    b, err_b = images(old)
    fields["periodic_integer_images_recovered"] = equal(a, b) and max(err_a, err_b) < 2e-5
    return fields


def alignn_fields(payload, old):
    g, lg, lat, y = payload
    h, lh, old_lat, old_y = old

    def edges(graph, other):
        return all(equal(x, z) for x, z in zip(graph.edges(order="eid"), other.edges(order="eid")))

    r, old_r = g.edata["r"], h.edata["r"]
    return {"x": equal(g.ndata["atom_features"], h.ndata["atom_features"]),
            "cell": equal(lat, old_lat), "label": equal(y, old_y),
            "edge_index": edges(g, h), "periodic_integer_images": equal(g.edata["images"], h.edata["images"]),
            "edge_vectors": equal(r, old_r, 2e-6), "distance": equal(r.norm(dim=1), old_r.norm(dim=1), 2e-6),
            "direction": equal(torch.nn.functional.normalize(r), torch.nn.functional.normalize(old_r), 2e-6),
            "line_edge_index": edges(lg, lh), "angle_cosines": equal(lg.edata["h"], lh.edata["h"], 2e-6)}


def normalized_ids(rows, key):
    return [(int(r["raw_index"]), r[key]) for r in rows]


def audit(a):
    h = a.historical_root
    mp = a.dataset == "mp2018"
    alignn = a.backbone == "alignn"
    upstream = verify(a.upstream, read_lock(a.root / "configs/UPSTREAM_LOCK.json")[a.backbone])
    adapter = Backbone(a.backbone, a.dataset, "formation", upstream)
    all_rows = defaultdict(list)
    for row in read_split(a.root / "data" / (a.dataset+"_split.csv")):
        all_rows[row["split"]].append(row)
    selected = [(split, i, rows[i]) for split, rows in all_rows.items()
                for i in (0, len(rows)//2, len(rows)-1)]
    raw_build = {}
    jdft = h / "AtomNet-main/AtomNet/dataset/jarvis"
    j_archive = jdft / "original/jdft_3d-8-18-2021.json.zip"
    archive = h / "MP2018/raw/megnet.json.zip" if mp else j_archive
    for row, atoms, y in archive_rows(archive, [p[2] for p in selected], a.dataset,
                                      "e_form" if mp else "formation_energy_peratom"):
        raw_build[int(row["raw_index"])] = (adapter.graph(atoms, y)[0], y)

    audit_rows = []
    identity = {}
    input_files = {}
    if mp:
        cache = h / "AtomNet-MP-GC-CNS/cache"
        shard_rows = {}
        prediction = h / "AtomNet-MP-GC-CNS/CNS10C/predictions/best_M0_seed204.csv"
        idx = [r for r in load_json(a.root/"results/PREDICTION_INDEX.json")
               if (r["campaign"], r["arm"], r["seed"], r["role"]) == ("mp2018-formation", "M0", 204, "best")][0]
        if digest(prediction) != idx["sha256"]:
            raise ValueError("MP frozen scored-label evidence hash differs")
        mp_labels = {int(r["raw_index"]): float(r["y_true_archive"]) for r in read_csv(prediction)}
        for split, rows in all_rows.items():
            found = []
            for meta in sorted(cache.glob(f"{split}_*.json")):
                d = load_json(meta)
                for j, item in enumerate(d["rows"]):
                    found.append(item)
                    shard_rows[split, int(item["raw_index"])] = (cache / d["file"], j, d["sha256"])
            identity[split] = normalized_ids(rows, "sample_id") == normalized_ids(found, "mp_id")
    else:
        ac = h / "ALIGNN-GC-CNS/CNS9C/prepared"
        test_ac = h / "ALIGNN-GC-CNS/CNS9D/prepared"
        ids = load_json(ac / "identities.json")
        historical_ids = {"train": ids["train"], "validation": ids["evaluation"], "test": load_json(test_ac / "rows.json")}
        for split, rows in all_rows.items():
            identity[split] = normalized_ids(rows, "sample_id") == normalized_ids(historical_ids[split], "jid")

    for split, index, row in selected:
        raw = int(row["raw_index"])
        recreated, y = raw_build[raw]
        if mp:
            path, offset, want = shard_rows[split, raw]
            actual = hash_once(path)
            if actual != want:
                raise ValueError(f"MP shard hash differs: {path.name}")
            packed = torch.load(str(path), mmap=True, map_location="cpu", weights_only=False)
            if isinstance(packed, dict):
                packed = packed["graphs"]
            if isinstance(packed, tuple):
                from torch_geometric.data import InMemoryDataset

                inst = InMemoryDataset(root=None)
                inst._data, inst.slices = packed[:2]
                old = inst.get(offset)
            else:
                old = packed[offset]
            if split == "test":
                label = np.float32(mp_labels[raw])
                label_source = "SHA256-bound archived scoring labels; native held cache uses a placeholder"
            else:
                label = old.y
                label_source = "cached formation target"
            checks = atomnet_fields(recreated, old, label)
        elif alignn:
            import lmdb
            folder = test_ac if split == "test" else ac
            native_split = "evaluation" if split == "validation" else split
            path = folder / f"{native_split}_{index//256*256:05d}.lmdb"
            info = load_json(path.with_suffix(".json"))
            if "sha256" in info and hash_once(path) != info["sha256"]:
                raise ValueError(f"ALIGNN shard hash differs: {path.name}")
            env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False)
            try:
                with env.begin() as tx:
                    item_raw, jid, packed = pickle.loads(tx.get(str(index).encode()))
            finally:
                env.close()
            checks = alignn_fields(recreated, packed)
            checks["payload_identity"] = (raw, row["sample_id"]) == (item_raw, jid)
            label_source = "cached formation target"
        else:
            native_split = "val" if split == "validation" else split
            pattern = f"dft_3d_2021_5.0_-1_formation_energy_peratom_123_{native_split}_atom_features(116d)_update01.json_electronegativity.pt"
            path = jdft / "processed" / pattern
            inst = pyg_ds(path)
            old = inst.get(index)
            checks = atomnet_fields(recreated, old, old.y)
            label_source = "cached formation target"
        input_files[path.relative_to(h).as_posix()] = {"sha256": hash_once(path), "bytes": path.stat().st_size}
        audit_rows.append({"split": split, "split_position_zero_based": index, "raw_index": raw,
                           "sample_id": row["sample_id"], "target": float(y), "label_source": label_source,
                           "checks": {k: bool(v) for k, v in checks.items()}})

    result = {"backbone": a.backbone, "dataset": a.dataset, "task": "formation",
              "split_totals": {k: len(v) for k, v in all_rows.items()}, "samples": audit_rows,
              "full_order_identity_sidecars": identity, "historical_input_files": input_files,
              "scope": "Three deterministic positions (first, middle, last) per split. Formation cache geometry and labels only.",
              "jarvis_pyg_order_basis": "Shared frozen JARVIS identity sidecar plus exact sampled PyG payload position",
              "tolerances": {"geometry_atol": 2e-6, "inferred_periodic_integer_atol": 2e-5},
              "status": "PASS" if all(identity.values()) and all(all(r["checks"].values()) for r in audit_rows)
              else "DIFFERENCE"}
    a.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(a.backbone, a.dataset, result["status"], len(audit_rows), "samples")


@lru_cache(maxsize=None)
def hash_once(path):
    return digest(path)


@lru_cache(maxsize=3)
def pyg_ds(path):
    from torch_geometric.data import InMemoryDataset
    data = InMemoryDataset(root=None)
    data._data, data.slices = torch.load(str(path), mmap=True, map_location="cpu", weights_only=False)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--historical-root", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--backbone", choices=("atomnet", "alignn"), required=True)
    p.add_argument("--dataset", choices=("jarvis", "mp2018"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.backbone == "alignn" and args.dataset != "jarvis":
        p.error("Historical ALIGNN graph caches are available only for JARVIS")
    audit(args)
