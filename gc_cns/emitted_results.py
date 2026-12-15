"""Summarize newly emitted replay NPZs without invoking the archived-result loader."""
from fractions import Fraction
import json
import math

import numpy as np
from .datasets import MANIFESTS, digest
from .evaluation import paired_bootstrap


VIEWS = ("official", "confirmed_only", "conservative")


def composition_keys(fractions, atom_counts=None):
    fractions = np.asarray(fractions, dtype=np.float64)
    if (fractions.ndim != 2 or fractions.shape[1] != 118 or not len(fractions)
            or not np.isfinite(fractions).all() or (fractions < 0).any()
            or not np.allclose(fractions.sum(axis=1), 1, atol=1e-12, rtol=0)):
        raise ValueError("Invalid 118-element fractions")
    if atom_counts is None:
        # V2 exports only fractions. Infer a bounded denominator and verify it
        # reconstructs every fraction. V3 records the actual atom counts.
        atom_counts = [math.lcm(*(Fraction(float(x)).limit_denominator(100_000).denominator
                                  for x in row if x)) for row in fractions]
    atoms = np.asarray(atom_counts)
    if (atoms.shape != (len(fractions),) or atoms.dtype.kind not in "iu"
            or (atoms < 1).any() or (atoms > 100_000).any()):
        raise ValueError("Invalid or unsupported total atom count")
    counts = np.rint(fractions * atoms[:, None]).astype(np.int64)
    if (not np.array_equal(counts.sum(axis=1), atoms)
            or not np.allclose(counts / atoms[:, None], fractions, atol=1e-12, rtol=0)):
        raise ValueError("Fractions do not reconstruct integer element counts")
    div = np.gcd.reduce(counts, axis=1)
    primitive = counts // div[:, None]
    return np.asarray(["|".join(f"{j+1}:{row[j]}" for j in np.flatnonzero(row)) for row in primitive])


def read_prediction(path):
    with np.load(path, allow_pickle=False) as f:
        receipt = json.loads(f["receipt"].item())
        recipe = receipt["recipe"]
        split = receipt.get("split", "test" if all(k + "_keep" in f for k in VIEWS) else "validation")
        if split not in {"test", "validation"} or receipt["checkpoint_role"] not in {"best", "last"}:
            raise ValueError("Unsupported prediction split or checkpoint role")
        if receipt["unit"] != recipe["unit"]:
            raise ValueError("Prediction units differ from recipe units")
        manifest = MANIFESTS[recipe["dataset"]]
        if receipt["unit"] != manifest[3].get(recipe["field"]):
            raise ValueError("Prediction units differ from the dataset target")
        checkpoint_sha = receipt["checkpoint_sha256"]
        if (len(checkpoint_sha) != 64
                or any(c not in "0123456789abcdef" for c in checkpoint_sha)):
            raise ValueError("Malformed checkpoint SHA256")
        raw, ids = f["raw_index"], f["sample_id"]
        y, p = f["target"].astype(np.float64), f["prediction"].astype(np.float64)
        if (raw.ndim != 1 or raw.dtype.kind not in "iu" or not len(raw) or (raw < 0).any()
                or len(np.unique(raw)) != len(raw) or ids.shape != raw.shape or ids.dtype.kind != "U"
                or (np.char.str_len(ids) == 0).any() or len(np.unique(ids)) != len(ids)
                or y.shape != raw.shape or p.shape != raw.shape
                or not np.isfinite(y).all() or not np.isfinite(p).all()):
            raise ValueError("Prediction rows are missing, nonunique or nonfinite")
        stable = np.asarray([f"{manifest[0]}:{int(x)}" for x in raw])
        if "stable_sample_id" in f and not np.array_equal(stable, f["stable_sample_id"]):
            raise ValueError("Stable sample IDs disagree with archive rows")
        group = composition_keys(f["fractions"], f["atom_count"] if "atom_count" in f else None)
        if group.shape != raw.shape:
            raise ValueError("Compositions and predictions have different row counts")
        error = p - y
        if not np.isfinite(error).all() or any(
                k in f and not np.array_equal(f[k], v)
                for k, v in (("signed_error", error), ("absolute_error", np.abs(error)))):
            raise ValueError("Stored residual disagrees with target and prediction")
        masks = {"official": np.ones(len(raw), dtype=bool)}
        if split == "test":
            for key in VIEWS:
                mask = f[key + "_keep"]
                if mask.dtype != np.bool_ or mask.shape != raw.shape:
                    raise ValueError("Invalid frozen view mask")
                masks[key] = mask
            official, confirmed, conservative = map(masks.get, VIEWS)
            if not official.all() or (confirmed & ~official).any() or (conservative & ~confirmed).any():
                raise ValueError("Test view masks disagree with their frozen nesting")
        order = np.argsort(raw, kind="stable")
        return {"receipt": receipt, "split": split, "raw": raw[order], "ids": ids[order],
                "target": y[order], "error": error[order], "group": group[order],
                "views": {k: v[order] for k, v in masks.items()}, "sha256": digest(path)}


def summarize(control_paths, candidate_paths, *, view="official", draws=2000, seed=20261126):
    if draws < 1 or seed < 0:
        raise ValueError("Bootstrap draws must be positive and the seed nonnegative")
    reference = None
    arms, inputs, per_seed = {}, [], []
    settings = ("key", "dataset", "backbone", "task", "field", "unit")
    for side, inputs_paths in (("control", control_paths), ("candidate", candidate_paths)):
        arms[side] = {}
        for path in inputs_paths:
            report = read_prediction(path)
            receipt = report["receipt"]
            recipe = receipt["recipe"]
            signature = tuple(recipe[k] for k in settings) + (report["split"], receipt["checkpoint_role"])
            if view not in report["views"] or not report["views"][view].any():
                raise ValueError("Requested view is empty or absent")
            if reference is None:
                reference = (report, signature)
            base, original_signature = reference
            if (signature != original_signature or
                    any(not np.array_equal(report[k], base[k])
                        for k in ("raw", "ids", "target", "group"))
                    or not np.array_equal(report["views"][view], base["views"][view])):
                raise ValueError("Inputs are not aligned in campaign, split, role, IDs, labels, compositions or view")
            model_seed = recipe["seed"]
            if type(model_seed) is not int or model_seed in arms[side]:
                raise ValueError(f"Invalid or duplicate seed on {side}")
            if any(x["side"] == side and x["arm"] != recipe["arm"] for x in inputs):
                raise ValueError("Use one recipe arm per side")
            error = report["error"][report["views"][view]]
            arms[side][model_seed] = error
            inputs.append({"side": side, "seed": model_seed, "arm": recipe["arm"],
                           "prediction_sha256": report["sha256"],
                           "checkpoint_sha256": receipt["checkpoint_sha256"]})
            per_seed.append({"side": side, "seed": model_seed,
                             "MAE": float(np.abs(error).mean()),
                             "RMSE": float(np.sqrt(np.square(error).mean()))})
    seeds = sorted(arms["control"])
    if seeds != sorted(arms["candidate"]) or len(seeds) < 2:
        raise ValueError("Two or more identical paired seeds are required on each side")
    mask = reference[0]["views"][view]
    groups = reference[0]["group"][mask]
    m = [np.asarray([arms[k][s] for s in seeds]) for k in ("control", "candidate")]
    if not all(np.isfinite(np.square(x)).all() for x in m):
        raise ValueError("Squared error overflows")
    metrics = {"MAE": [np.abs(x).mean(axis=1) for x in m],
               "RMSE": [np.sqrt(np.square(x).mean(axis=1)) for x in m]}
    summary = {}
    for metric, (control, candidate) in metrics.items():
        delta = control - candidate
        summary[metric] = {
            "control": {"mean": float(control.mean()), "sample_sd": float(control.std(ddof=1))},
            "candidate": {"mean": float(candidate.mean()), "sample_sd": float(candidate.std(ddof=1))},
            "relative_improvement_pct": float(100 * delta.mean() / control.mean()) if control.mean() else None,
            "delta_control_minus_candidate": delta.tolist(), "candidate_wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
        }
    # The frozen paired bootstrap cannot report relative effects when the
    # baseline error is zero. Still compute the absolute interval in that case.
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    if np.bincount(inverse, weights=np.abs(m[0]).mean(axis=0)).min() > 0:
        ci = paired_bootstrap(np.abs(m[0]), np.abs(m[1]), groups, draws=draws, seed=seed)
        summary["MAE"]["bootstrap_95"] = {"absolute": ci["absolute_ci95"],
                                          "relative_pct": ci["relative_ci95"]}
    else:
        summary["MAE"]["bootstrap_95"] = cluster_interval(m, inverse, counts, draws, seed, squared=False)
    summary["RMSE"]["bootstrap_95"] = cluster_interval(m, inverse, counts, draws, seed, squared=True)
    return {"campaign": reference[1][0], "unit": reference[1][5], "split": reference[1][6],
            "role": reference[1][7], "view": view, "samples": int(mask.sum()),
            "seeds": seeds, "composition_clusters": len(counts), "bootstrap_draws": draws,
            "bootstrap_seed": seed, "inputs": inputs, "per_seed": per_seed, "summary": summary}


def cluster_interval(errors, inverse, counts, draws, seed, *, squared):
    sums = [np.stack([np.bincount(inverse, weights=r, minlength=len(counts))
                      for r in (np.square(x) if squared else np.abs(x))]) for x in errors]
    rng = np.random.Generator(np.random.PCG64(seed))
    delta, denominator = [], []
    for i in range(0, draws, 64):
        sample = rng.integers(len(counts), size=(min(64, draws-i), len(counts)))
        size = counts[sample].sum(axis=1)
        means = [s[:, sample].sum(axis=-1)/size for s in sums]
        by_arm = [(np.sqrt(x) if squared else x).mean(axis=0) for x in means]
        delta.extend(by_arm[0] - by_arm[1])
        denominator.extend(by_arm[0])
    return {"absolute": np.quantile(delta, [.025, .975]).tolist(),
            "relative_pct": np.quantile(100 * np.asarray(delta)/denominator, [.025, .975]).tolist()
            if min(denominator) > 0 else None}
