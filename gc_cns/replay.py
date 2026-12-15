"""Public data, training, calibration, inference and prediction-scoring entry points."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from .datasets import MANIFESTS, digest
from .recipes import ARMS, load_json, resolve
from .upstream import acquire, read_lock, verify


FIGSHARE = {"jarvis": 29204826, "mp2018": 26724977}


def json_out(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def fetch_data(dataset, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "raw.zip"
        urlretrieve(f"https://figshare.com/ndownloader/files/{FIGSHARE[dataset]}", path)
        if digest(path) != MANIFESTS[dataset][0]:
            raise ValueError("Downloaded database SHA256 differs from frozen bytes")
        path.rename(destination)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="GC-CNS distribution root")
    subs = p.add_subparsers(dest="cmd", required=True)
    up = subs.add_parser("upstream")
    up.add_argument("backbone", choices=["atomnet", "alignn"])
    up.add_argument("--output", required=True)
    select = up.add_mutually_exclusive_group()
    select.add_argument("--archive")
    select.add_argument("--verify-only", action="store_true")
    cfg = subs.add_parser("config-check")
    cfg.add_argument("--output")
    score = subs.add_parser("results")
    score.add_argument("--assets", required=True)
    score.add_argument("--campaign", choices=ARMS, action="append")
    score.add_argument("--balance")
    score.add_argument("--output", required=True)
    stats = subs.add_parser("summarize", help="Analyze paired NPZs produced by evaluate")
    stats.add_argument("--control", nargs="+", required=True)
    stats.add_argument("--candidate", nargs="+", required=True)
    stats.add_argument("--view", choices=("official", "confirmed_only", "conservative"), default="official")
    stats.add_argument("--draws", type=int, default=2000)
    stats.add_argument("--bootstrap-seed", type=int, default=20261126)
    stats.add_argument("--output", required=True)
    for cmd in ("prepare", "train", "calibrate", "evaluate", "smoke"):
        q = subs.add_parser(cmd)
        q.add_argument("campaign", choices=ARMS)
        q.add_argument("--arm")
        q.add_argument("--seed", type=int, default=204)
        q.add_argument("--upstream", required=True)
        q.add_argument("--output", required=True)
        q.add_argument("--device", default="cpu")
        if cmd == "prepare":
            entry = q.add_mutually_exclusive_group(required=True)
            entry.add_argument("--archive")
            entry.add_argument("--download-to")
            q.add_argument("--split", nargs="+", choices=("train", "validation", "test"),
                           default=["train", "validation"])
            q.add_argument("--limit", type=int)
            q.add_argument("--shard-size", type=int, default=128)
        elif cmd != "smoke":
            q.add_argument("--cache", required=True)
            q.add_argument("--cache-shards", type=int, default=4)
            q.add_argument("--preload", action="store_true",
                           help="Read the graph shards into RAM before training or scoring")
            if cmd == "calibrate":
                q.add_argument("--references", type=Path, required=True,
                               help="Directory containing report-pinned reference checkpoint bytes")
                q.add_argument("--plan", type=Path, help="Override using an independently frozen plan")
            elif cmd == "train":
                q.add_argument("--resume", nargs=2, metavar=("FILE", "SHA256"))
                q.add_argument("--initial", nargs=2, metavar=("FILE", "SHA256"))
                q.add_argument("--orders", nargs=2, metavar=("FILE", "SHA256"))
                q.add_argument("--order-proof", nargs=2, metavar=("FILE", "SHA256"))
                q.add_argument("--fresh-order", action="store_true", help="Do not claim the historical order")
                q.add_argument("--stop-file")
            else:
                q.add_argument("--checkpoint", nargs=2, metavar=("FILE", "SHA256"), required=True)
                q.add_argument("--role", choices=["best", "last"], required=True)
                q.add_argument("--trust-legacy-role", action="store_true",
                               help="Attest the role of a legacy checkpoint outside the frozen prediction index")
                q.add_argument("--atomref-coefficients", nargs=2, metavar=("NPY_OR_CSV", "SHA256"))
                q.add_argument("--split", choices=("validation", "test"), required=True)
    return p


def from_pin(asset, reader):
    path, expected = asset
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or digest(path) != expected:
        raise ValueError(f"Input SHA256 mismatch: {path}")
    return reader(path)


def official_plan(root, recipe, references, override=None):
    f = override or root / "configs/calibration_plans" / (
        "jarvis-rms.json" if recipe.arm == "N1" else recipe.key + ".json")
    plan = load_json(f)
    references = Path(references).resolve()
    manifest_path = references / "ASSET_MANIFEST.json"
    manifest = load_json(manifest_path) if manifest_path.is_file() else None
    if manifest is not None and manifest["schema"] != "gc-cns-calibration-assets-v1":
        raise ValueError("Unrecognized calibration asset manifest")
    for item in plan["references"]:
        if manifest is not None:
            alias = manifest["calibration_references"][item["file"]]
            if alias["sha256"] != item["sha256"]:
                raise ValueError("Calibration asset alias differs from frozen plan SHA256")
            relative = manifest["objects"][item["sha256"]]["file"]
        else:
            relative = item["file"]
        path = (references / relative).resolve()
        if not path.is_relative_to(references):
            raise ValueError("Calibration reference path escapes its supplied root")
        item["checkpoint"] = path
    return plan


def archived_role(root, recipe, role, checkpoint_sha):
    records = load_json(root / "results/PREDICTION_INDEX.json")
    known = [x for x in records if x["checkpoint_sha256"] == checkpoint_sha]
    match = any((x["campaign"], x["arm"], x["seed"], x["role"]) ==
                (recipe.key, recipe.arm, recipe.seed, role) for x in known)
    if known and not match:
        raise ValueError("Frozen checkpoint hash belongs to a different role or experiment")
    return match


def read_coefficients(path):
    import numpy as np

    if Path(path).suffix.lower() != ".csv":
        return np.load(path, allow_pickle=False)
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 118 or {int(r["atomic_number"]) for r in rows} != set(range(1, 119)):
        raise ValueError("Expected one AtomRef coefficient per atomic number")
    return np.asarray([float(r["mu_eV_atom"]) for r in
                       sorted(rows, key=lambda r: int(r["atomic_number"]))], dtype=np.float64)


def main():
    args = parser().parse_args()
    root = args.root.resolve()
    if args.cmd == "upstream":
        pin = read_lock(root / "configs/UPSTREAM_LOCK.json")[args.backbone]
        result = (verify(args.output, pin) if args.verify_only else
                  acquire(pin, args.output, args.archive))
        print(f"{args.backbone} {pin['commit']} verified at {result}")
        return

    if args.cmd == "config-check":
        recipes = [resolve(root, key, arm, seed).identity() for key, arms in ARMS.items()
                   for arm in arms for seed in range(204, 207 if key == "alignn-formation" else 209)]
        with (root / "EXPERIMENT_REGISTRY.csv").open(encoding="utf-8", newline="") as f:
            registered = list(csv.DictReader(f))
        mapping = {"CNS7B": "jarvis-formation", "CNS9D": "alignn-formation",
                   "CNS10C": "mp2018-formation", "CNS15F": "jarvis-total",
                   "CNS16C": "jarvis-formation", "POST-CRED-S3": "jarvis-formation",
                   "CNS17F-JARVIS": "jarvis-bandgap", "CNS17F-MP": "mp2018-bandgap"}
        expected = {(mapping[v["stage"]], v["arm"], int(v["seed"]), int(v["epochs"]),
                     int(v["updates"]), v["unit"]) for v in registered}
        observed = {(v["key"], v["arm"], v["seed"], v["epochs"],
                     v["epochs"] * math.ceil(v["counts"][0] / v["batch"]), v["unit"]) for v in recipes}
        if len(recipes) != 102 or len(registered) != 102 or expected != observed:
            raise ValueError("Public recipes disagree with the 102-model design")
        if args.output:
            json_out(args.output, recipes)
        print(f"Parsed {len(recipes)} registered formal model configurations.")
        return
    if args.cmd == "results":
        from .prediction_replay import run
        scored = run(root, args.assets, args.campaign, args.balance)
        json_out(args.output, scored)
        print(f"Replayed {len(scored['official_gates'])} official gates from prediction files.")
        return
    if args.cmd == "summarize":
        from .emitted_results import summarize
        scored = summarize(args.control, args.candidate, view=args.view, draws=args.draws,
                           seed=args.bootstrap_seed)
        json_out(args.output, scored)
        print(f"Calculated statistics for {len(scored['seeds'])} paired seeds and {scored['samples']} samples.")
        return

    import numpy as np
    import torch

    from .backbones import Backbone
    from .checkpoint_roles import check_inference
    from .graph_cache import GraphCache, build
    from .train_replay import (calibrate, check_cache, checkpoint, extract_state, make_loader,
                               predict_split, train)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    recipe = resolve(root, args.campaign, args.arm or ARMS[args.campaign][0], args.seed)
    torch.set_num_threads(1 if args.cmd in {"smoke", "prepare"} else recipe.threads)
    upstream = verify(args.upstream, read_lock(root / "configs/UPSTREAM_LOCK.json")[recipe.backbone])
    adapter = Backbone(recipe.backbone, recipe.dataset, recipe.task, upstream)
    if args.cmd == "smoke":
        from .smoke_replay import smoke
        result = smoke(adapter, recipe, args.output, args.device)
        json_out(Path(args.output) / "smoke_receipt.json", result)
        print(json.dumps(result))
        return
    if args.cmd == "prepare":
        if len(args.split) != len(set(args.split)):
            raise ValueError("Repeated split argument")
        archive = args.archive or args.download_to
        if args.download_to:
            fetch_data(recipe.dataset, archive)
        split = root / "data" / (recipe.dataset + "_split.csv")
        build(adapter, split, archive, recipe.field, args.output, args.split, args.shard_size, args.limit)
        return

    def data(split):
        found = GraphCache(args.cache, split, keep=args.cache_shards)
        check_cache(found, recipe, split, False)
        current_split = root / "data" / (recipe.dataset + "_split.csv")
        if found.meta["source"]["split_sha256"] != digest(current_split):
            raise ValueError("Cache is not bound to the bundled split manifest")
        from .datasets import read_split
        expected = [r for r in read_split(current_split) if r["split"] == split]
        if [{k: v for k, v in row.items() if k != "location"} for row in found.rows] != expected:
            raise ValueError("Frozen cache sample identities or order differ")
        if args.preload:
            found.keep = len(found.meta["shards"])
            for i in sorted(range(len(found.rows)), key=lambda j: found.rows[j]["location"]):
                found[i]
        return found

    if args.cmd == "train":
        output = Path(args.output)
        completed = output / "completed.json"
        if completed.exists():
            raise FileExistsError(completed)
        array = from_pin(args.orders, lambda p: np.load(p, allow_pickle=False)) if args.orders else None
        if args.order_proof and args.fresh_order:
            raise ValueError("Choose a frozen order proof or a fresh run")
        if args.order_proof:
            proof = from_pin(args.order_proof, load_json)
        elif args.fresh_order or recipe.arm == "F0":
            proof = None
        else:
            proofs = load_json(root / "configs/SAMPLER_REFERENCE.json")
            proof = proofs[recipe.key][str(recipe.seed)]
        receipt = train(adapter, recipe, data("train"), data("validation"), output, args.device,
                        resume=args.resume, orders=array, initial=args.initial,
                        order_proof=proof, stop_path=args.stop_file)
        json_out(completed if receipt["status"] == "COMPLETE" else
                 output / f"paused_at_update_{receipt['updates']}.json", receipt)
    elif args.cmd == "calibrate":
        fixed = official_plan(root, recipe, args.references, args.plan)
        result = calibrate(adapter, recipe, data("train"), fixed, args.device)
        json_out(args.output, result)
    elif args.cmd == "evaluate":
        hashed = checkpoint(*args.checkpoint)
        attested = archived_role(root, recipe, args.role, args.checkpoint[1])
        check_inference(hashed, recipe, args.role, archived=attested or args.trust_legacy_role)
        model = adapter.model(args.device)
        model.load_state_dict(extract_state(hashed))
        mu = hashed.get("atomref")
        if args.atomref_coefficients:
            if recipe.mode != "atomref":
                raise ValueError("External AtomRef coefficients require the AtomRef recipe")
            supplied = from_pin(args.atomref_coefficients, read_coefficients)
            if mu is not None and not np.array_equal(mu, supplied):
                raise ValueError("External AtomRef coefficients disagree with the checkpoint")
            mu = supplied
        if recipe.mode == "atomref" and (mu is None or np.asarray(mu).shape != (118,)
                                         or not np.isfinite(mu).all()):
            raise ValueError("AtomRef evaluation requires frozen FP64 coefficients")
        dataset = data(args.split)
        loader = make_loader(adapter, dataset, recipe, torch.Generator().manual_seed(recipe.seed))
        record = predict_split(adapter, model, loader, args.device, mu)
        error = record["prediction"] - record["target"]
        record["signed_error"] = error
        record["absolute_error"] = np.abs(error)
        if args.split == "test":
            record["stable_sample_id"] = np.array(
                [f"{MANIFESTS[recipe.dataset][0]}:{x}" for x in record["raw_index"]])
            for key in ("official", "confirmed_only", "conservative"):
                record[key + "_keep"] = np.array([r[key] == "1" for r in dataset.rows])
        record["receipt"] = np.array(json.dumps({"schema": "gc-cns-prediction-v3", "recipe": recipe.identity(),
                                                 "split": args.split, "checkpoint_role": args.role,
                                                 "checkpoint_sha256": args.checkpoint[1], "unit": recipe.unit,
                                                 "checkpoint_role_source":
                                                 "embedded_v3" if hashed.get("checkpoint_schema") else
                                                 ("frozen_prediction_index" if attested else "caller_legacy_role"),
                                                 "evaluation_cache_sha256": digest(dataset.root / "manifest.json")}))
        with Path(args.output).open("xb") as f:
            np.savez_compressed(f, **record)
        print(json.dumps({"n": len(error), "mae": float(np.abs(error).mean()),
                          "rmse": float(np.sqrt(np.square(error).mean())), "unit": recipe.unit}))


if __name__ == "__main__":
    main()
