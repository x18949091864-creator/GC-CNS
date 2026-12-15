"""Verify CPU batch-order generation without reading datasets or updating a model."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from gc_cns.backbones import Backbone
from gc_cns.datasets import read_split
from gc_cns.recipes import ARMS, load_json, resolve
from gc_cns.train_replay import orders_for, seed_all
from gc_cns.upstream import read_lock, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", choices=ARMS)
    p.add_argument("--upstream", required=True)
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    proof = load_json(a.root / "configs/SAMPLER_REFERENCE.json")[a.campaign]
    n = 0
    for seed, record in proof.items():
        spec = resolve(a.root, a.campaign, ARMS[a.campaign][0], int(seed))
        mode = spec.sampler
        raw = np.asarray([int(r["raw_index"]) for r in read_split(
            a.root / "data" / (spec.dataset + "_split.csv")) if r["split"] == "train"])
        if mode in ("private-randperm", "key32"):
            orders = orders_for(len(raw), spec.epochs, spec.seed, mode)
        else:
            upstream = verify(a.upstream, read_lock(a.root / "configs/UPSTREAM_LOCK.json")[spec.backbone])
            seed_all(spec.seed)
            Backbone(spec.backbone, spec.dataset, spec.task, upstream).model("cpu")
            orders = orders_for(len(raw), spec.epochs, spec.seed, mode, torch.get_rng_state())
        for epoch, (order, expected) in enumerate(zip(orders, record["sha256_le_int64"], strict=True)):
            value = raw[order] if record["encoding"] == "raw" else order
            if hashlib.sha256(np.asarray(value, dtype="<i8").tobytes()).hexdigest() != expected:
                raise ValueError(f"{a.campaign} seed {seed} epoch {epoch + 1}: batch order differs")
            n += 1
    print(a.campaign, n, "epoch fingerprints matched")


if __name__ == "__main__":
    main()
