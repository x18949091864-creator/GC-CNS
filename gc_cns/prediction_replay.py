"""Score verified prediction files, using frozen identities rather than row positions."""
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .datasets import MANIFESTS, digest, read_split
from .evaluation import paired_bootstrap


STAGES = {"CNS7B": "jarvis-formation", "CNS9D": "alignn-formation",
          "CNS10C": "mp2018-formation", "CNS15F": "jarvis-total",
          "CNS16C": "jarvis-formation", "POST-CRED-S3": "jarvis-formation",
          "CNS17F-JARVIS": "jarvis-bandgap", "CNS17F-MP": "mp2018-bandgap"}
VIEWS = ("official", "confirmed_only", "conservative")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def native_predictions(path, item, dataset, manifest):
    path = Path(path)
    if digest(path) != item["sha256"]:
        raise ValueError(f"Frozen prediction SHA256 mismatch: {path.name}")
    prefix = MANIFESTS[dataset][0]
    if path.suffix == ".npz":
        columns = np.load(path, allow_pickle=False)
        with columns as r:
            ids = r["sample_id"]
            stable = r["stable_sample_id"]
            raw = r["raw_index"]
            target = r["target_eV"]
            pred = r["predicted_eV"].astype(np.float64)
            group = r["reduced_composition"]
            error_saved = r["absolute_error_eV"]
            job = json.loads(r["receipt"].item())["job"]
            if (job["arm"], job["seed"], job["checkpoint_role"], job["checkpoint_sha256"]) != (
                    item["arm"], item["seed"], item["role"], item["checkpoint_sha256"]):
                raise ValueError("Bandgap receipt identity mismatch")
            masks = {k: r[k + "_keep"] for k in VIEWS}
    else:
        r = read_csv(path)
        if not r:
            raise ValueError("Empty prediction file")
        format_pairs = (("target", "prediction"), ("y_true", "y_pred"),
                        ("true_formation_energy", "predicted_formation_energy"),
                        ("true_total_energy", "predicted_total_energy"))
        target_key, pred_key = next((a, b) for a, b in format_pairs if a in r[0] and b in r[0])
        target = np.array([float(x[target_key]) for x in r])
        pred = np.array([float(x[pred_key]) for x in r])
        ids = np.array([x.get("jid", x.get("mp_id")) for x in r])
        raw = np.array([int(x["raw_index"]) for x in r])
        stable = np.array([x.get("stable_sample_id", x.get("sample_id", f"{prefix}:{i}")) for x, i in zip(r, raw)])
        group = np.array([x["composition"] for x in r])
        error_saved = np.array([float(x["absolute_error"]) for x in r])
        if any((x["arm"], int(x["seed"]),
                x.get("checkpoint_type", x.get("checkpoint_role", item["role"])),
                x.get("checkpoint_sha256", x.get("checkpoint_hash", item["checkpoint_sha256"]))) !=
               (item["arm"], item["seed"], item["role"], item["checkpoint_sha256"]) for x in r):
            raise ValueError("CSV prediction rows disagree with indexed model")
        masks = {k: np.array([x[k + "_keep"] == "1" for x in r]) for k in VIEWS
                 if k + "_keep" in r[0]}

    if len(raw) != len(set(raw)) or len(raw) != len(manifest):
        raise ValueError("Incomplete or nonunique test identities")
    positions = {int(x): i for i, x in enumerate(raw)}
    try:
        order = [positions[int(r["raw_index"])] for r in manifest]
    except KeyError as e:
        raise ValueError(f"Unexpected test raw identity: {e}") from e
    if (not np.array_equal(ids[order], [r["sample_id"] for r in manifest])
            or not np.array_equal(stable[order], [f"{prefix}:{r['raw_index']}" for r in manifest])):
        raise ValueError("Stable identities do not match the frozen split")
    truth_masks = {k: np.array([r[k] == "1" for r in manifest]) for k in VIEWS}
    if any(not np.array_equal(v[order], truth_masks[k]) for k, v in masks.items()):
        raise ValueError("Prediction mask differs from frozen split")
    if not np.isfinite(target).all() or not np.isfinite(pred).all() or not np.allclose(
            np.abs(pred - target), error_saved, atol=1e-10, rtol=1e-10):
        raise ValueError("Prediction, target and saved residual disagree")
    return stable[order], group[order], target[order], pred[order], truth_masks


def fixed_stencils(path, stable):
    """Read the archived CNS8C1 atom-fraction stencil without recomputing competitors."""
    want = "8693efcf06c87bcd81846d1a67b3426bbe585672b6fdef6d71ffd874dda77e70"
    if digest(path) != want:
        raise ValueError("CNS8C1 frozen stencil manifest SHA256 mismatch")
    ix = {identity: i for i, identity in enumerate(stable)}
    output = defaultdict(list)
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["solver_status"] != "optimal_certified":
                continue
            weight = [Fraction(x) for x in row["coefficients"]]
            if sum(weight) != 1 or row["composition_balance_residual"] > 1e-12:
                raise ValueError("Invalid archived composition balance")
            ids = [row["target_id"], *row["competitor_ids"]]
            coeff = np.array([1., *[-float(w) for w in weight]])
            truth = float(Fraction(row["dft_difference_eV_atom"]))
            output[row["cohort"]].append(([ix[key] for key in ids], coeff, truth))
    return output


def _summarize(prediction, target):
    e = prediction - target
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt(np.square(e).mean())),
            "n": len(e)} if len(e) else {"mae": None, "rmse": None, "n": 0}


def _same_pairs(groups, mask):
    by_group = defaultdict(list)
    for i in np.flatnonzero(mask):
        by_group[groups[i]].append(i)
    pairs = [xy for block in by_group.values() for xy in combinations(block, 2)]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T


def _relative(pred, truth, pairs):
    a, b = pairs
    p, t = pred[a] - pred[b], truth[a] - truth[b]
    eligible = np.abs(t) > 1e-8
    wins = eligible & (np.abs(p) > 1e-8) & (np.sign(t) == np.sign(p))
    return _summarize(p, t) | {"pairs": len(t), "eligible": int(eligible.sum()),
                              "ranking_accuracy": float(wins.sum()/eligible.sum())
                              if eligible.any() else None}


def _balance(stencils, pred):
    output = {}
    for cohort, rows in stencils.items():
        p = np.array([coeff @ pred[ix] for ix, coeff, _ in rows])
        truth = np.array([target for _, _, target in rows])
        use = np.abs(truth) > 1e-8
        output[cohort] = _summarize(p, truth) | {
            "ranking_accuracy": float(((np.sign(p[use]) == np.sign(truth[use]))
                                        & (np.abs(p[use]) > 1e-8)).mean()) if use.any() else None}
    return output


def run(root, asset_root, include=None, balance=None):
    root, asset_root = Path(root), Path(asset_root)
    entries = json.loads((root / "results/PREDICTION_INDEX.json").read_text(encoding="utf-8"))
    gates = read_csv(root / "results/reference/formal_gates.csv")
    groups = sorted({x["campaign"] for x in entries} if include is None else set(include))
    if set(groups) - {x["campaign"] for x in entries}:
        raise ValueError("Unindexed result campaign")
    per_seed, aggregate, comparisons, reproduced, mechanisms = [], [], [], [], []
    for campaign in groups:
        dataset = "mp2018" if campaign.startswith("mp2018") else "jarvis"
        rows = [r for r in read_split(root / "data" / (dataset + "_split.csv")) if r["split"] == "test"]
        predictions, canonical = {}, None
        stencils = None
        pairs = {}
        for x in (x for x in entries if x["campaign"] == campaign):
            data = native_predictions(asset_root / x["file"], x, dataset, rows)
            ids, comp, target, pred, views = data
            if canonical is None:
                canonical = ids, comp, target
                if campaign == "jarvis-formation":
                    pairs = {k: _same_pairs(comp, mask) for k, mask in views.items()}
                    if balance is not None:
                        stencils = fixed_stencils(balance, ids)
            elif any(not np.array_equal(a, b) for a, b in zip(canonical, (ids, comp, target))):
                raise ValueError(f"Paired identity, composition, or label mismatch: {x['file']}")
            arm, role, seed = (x[k] for k in ("arm", "role", "seed"))
            keys = {"campaign": campaign, "role": role, "seed": seed, "arm": arm}
            for name, mask in views.items():
                subgroups = {"all": mask}
                if campaign.endswith("-bandgap"):
                    subgroups |= {"zero": mask & (target == 0), "positive": mask & (target > 0)}
                for subgroup, selected in subgroups.items():
                    per_seed.append(keys | {"view": name, "subgroup": subgroup} |
                                    _summarize(pred[selected], target[selected]))
            if campaign == "jarvis-formation":
                metrics = {name: _relative(pred, target, ix) for name, ix in pairs.items()}
                mechanisms.append(keys | {"same_composition": metrics,
                                          "fixed_balance": _balance(stencils, pred) if stencils else None})
            predictions[role, arm, seed] = pred
        if not predictions:
            raise ValueError(f"Missing indexed prediction campaign {campaign}")
        seeds_of = defaultdict(list)
        for role, arm, seed in predictions:
            seeds_of[role, arm].append(seed)
        for gate in (g for g in gates if STAGES[g["stage"]] == campaign):
            control, candidate = gate["control"], gate["candidate"]
            for role in ("best", "last"):
                sc, st = [sorted(seeds_of[role, a]) for a in (control, candidate)]
                if role == "last" and not (sc and st):
                    continue
                if sc != st or len(sc) != int(gate["n_seeds"]):
                    raise ValueError(f"Incomplete seed pairs: {gate['stage']}, {role}, {control}")
                for name, mask in views.items():
                    left, right = [np.stack([np.abs(predictions[role, a, s][mask] - target[mask])
                                             for s in sc]) for a in (control, candidate)]
                    req_pct, req_wins = float(gate["gate_threshold_pct"]), int(gate["gate_min_wins"])
                    stats = paired_bootstrap(left, right, comp[mask], minimum_pct=req_pct, minimum_wins=req_wins)
                    stats.update({"stage": gate["stage"], "control": control, "candidate": candidate,
                                  "role": role, "view": name})
                    if role == "best" and name == "official":
                        # Original frozen verdict is checked separately from prediction scoring.
                        if stats["gate"] != gate["frozen_gate"] or stats["wins"] != int(gate["wins"]):
                            raise ValueError(f"Frozen gate or win count mismatch: {stats}")
                        stats["delta_from_archived_pct"] = (
                            stats["relative_improvement_pct"] - float(gate["relative_improvement_pct"]))
                        stats["archived_ci95"] = [float(gate["bootstrap_relative_low_pct"]),
                                                  float(gate["bootstrap_relative_high_pct"])]
                        reproduced.append(stats)
                    else:
                        stats["gate"] = "NOT_APPLIED"
                    comparisons.append(stats)
    totals = defaultdict(list)
    signature = ("campaign", "role", "arm", "view", "subgroup")
    for row in per_seed:
        totals[tuple(row[k] for k in signature)].append(row)
    for key, pool in totals.items():
        rec = dict(zip(signature, key)) | {"seeds": len(pool)}
        for metric in ("mae", "rmse"):
            valid = [r[metric] for r in pool if r[metric] is not None]
            rec[metric + "_mean"] = float(np.mean(valid)) if valid else None
            rec[metric + "_sample_sd"] = float(np.std(valid, ddof=1)) if len(valid) > 1 else None
        aggregate.append(rec)
    return {"per_seed": per_seed, "aggregate": aggregate, "comparisons": comparisons,
            "official_gates": reproduced, "mechanisms": mechanisms}
