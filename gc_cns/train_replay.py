"""Public training, checkpoint, inference, and fixed-reference calibration."""
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from .atomref import fit_reference
from .backbones import collate
from .calibration import anchoring, grad_norm
from .checkpoint_roles import check_recovery, require_role, tag
from .composition import basis, control_bases
from .datasets import digest
from .losses import auxiliary_loss, project, rms_loss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None)


def restore_rng(state, device):
    py, npstate, cpu, cuda = state
    random.setstate(py)
    np.random.set_state(npstate)
    torch.set_rng_state(cpu)
    if cuda is not None and torch.device(device).type == "cuda":
        torch.cuda.set_rng_state(cuda, device)


def model_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def atomic_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def checkpoint(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checkpoint SHA256 mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def extract_state(payload):
    for k in ("model", "state_dict", "model_state_dict", "model_state"):
        if k in payload and isinstance(payload[k], dict):
            return payload[k]
    if payload and all(isinstance(x, torch.Tensor) for x in payload.values()):
        return payload
    raise ValueError("Unrecognized checkpoint state layout")


def objective(adapter, pred, y, c, mode, weight, seed, step, mu=None, raw_targets=None):
    if mode == "atomref":
        reference = c @ mu
        residual = torch.as_tensor(np.asarray(raw_targets) - reference, dtype=y.dtype, device=y.device)
        restored = (pred.detach().double() + torch.as_tensor(reference, device=y.device)).to(y.dtype)
        return adapter.loss(pred, residual), pred[:0].sum(), restored
    base = adapter.loss(pred, y)
    if mode == "off":
        return base, pred[:0].sum(), pred
    q = project(c, "chemical" if mode == "rms" else mode, seed, step)
    aux = (rms_loss if mode == "rms" else auxiliary_loss)(pred, y, q)
    return base + weight * aux, aux, pred


def loader_seed(domain, seed, epoch):
    data = f"CNS9B-R1|{domain}|{seed}|{epoch}".encode("ascii")
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "little")


def orders_for(n, epochs, seed, style, model_rng=None):
    gen = torch.Generator().manual_seed(seed)
    if style == "private-randperm":
        return np.stack([torch.randperm(n, generator=gen, dtype=torch.int32).numpy()
                         for _ in range(epochs)])
    if style == "key32":
        return np.stack([torch.randperm(n, generator=torch.Generator().manual_seed(
            loader_seed("permutation", seed, epoch))).numpy() for epoch in range(epochs)])
    if style == "native-loader-stream" and model_rng is not None:
        # Persistent native loaders consume the first train and validation iterator seeds.
        gen.set_state(model_rng)
        generated = []
        for epoch in range(epochs):
            if epoch == 0:
                torch.empty((), dtype=torch.int64).random_(generator=gen)
            sampler_seed = int(torch.empty((), dtype=torch.int64).random_(generator=gen))
            generated.append(torch.randperm(n, generator=torch.Generator().manual_seed(sampler_seed)).numpy())
            if epoch == 0:
                torch.empty((), dtype=torch.int64).random_(generator=gen)
        return np.stack(generated)
    raise ValueError("This sampler needs the initialized model RNG or the native DataLoader")


def validate_orders(orders, n, epochs):
    if orders.dtype.kind not in "iu" or orders.shape != (epochs, n):
        raise ValueError("Frozen sampler shape or dtype mismatch")
    expected = np.arange(n)
    for order in orders:
        if not np.array_equal(np.sort(order), expected):
            raise ValueError("Expected each epoch to cover the full training split once")


def check_cache(cache, recipe, split, smoke):
    meta = cache.meta
    if (meta["backbone"], meta["dataset"], meta["task"]) != (recipe.backbone, recipe.dataset, recipe.task):
        raise ValueError("Backbone or task does not match graph cache")
    if not smoke and (meta["source"].get("field") != recipe.field or meta["source"].get("subset", True)
                      or len(cache) != recipe.counts[("train", "validation", "test").index(split)]):
        raise ValueError(f"Expected the frozen full {split} graph split and target")


def predict_split(adapter, model, loader, device, mu=None, selection=False):
    model.eval()
    ids, outputs, targets, compositions, atom_counts = [], [], [], [], []
    with torch.inference_mode():
        for inputs, y, c, identities in loader:
            counts = inputs[0].batch_num_nodes() if adapter.name == "alignn" else inputs.natoms
            atom_counts.extend(counts.reshape(-1).tolist())
            pred = adapter.predict(model, inputs, device)
            if mu is not None:
                pred = pred.double() + torch.as_tensor(c @ mu, device=device)
                if selection:
                    pred = pred.to(y.dtype)
            ids.extend(identities)
            outputs.extend(pred.cpu().tolist())
            fp32_labels = selection or adapter.task == "formation"
            targets.extend(y.tolist() if fp32_labels else [x[2] for x in identities])
            compositions.extend(c)
    return {"sample_id": np.asarray([x[0] for x in ids]), "raw_index": np.asarray([x[1] for x in ids]),
            "target": np.asarray(targets, dtype=np.float64),
            "prediction": np.asarray(outputs, dtype=np.float64),
            "fractions": np.asarray(compositions, dtype=np.float64),
            "atom_count": np.asarray(atom_counts, dtype=np.int64)}


def make_loader(adapter, data, recipe, generator, *, sampler=None, smoke=False):
    from functools import partial

    workers = 0 if smoke else recipe.workers
    return DataLoader(data, sampler=sampler, batch_size=recipe.batch,
                      collate_fn=partial(collate, name=adapter.name), num_workers=workers,
                      persistent_workers=bool(workers), generator=generator,
                      pin_memory=bool(workers), drop_last=False)


def train(adapter, recipe, train_data, validation, output, device, *, smoke=False, resume=None,
          orders=None, initial=None, order_proof=None, stop_path=None):
    check_cache(train_data, recipe, "train", smoke)
    check_cache(validation, recipe, "validation", smoke)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=bool(resume))
    seed_all(recipe.seed)
    model = adapter.model(device)
    batches = math.ceil(len(train_data) / recipe.batch)
    opt, sch = adapter.optimizer(model, batches * recipe.epochs, recipe.pct_start)
    train_generator = torch.Generator().manual_seed(recipe.seed + 100000)
    val_generator = torch.Generator().manual_seed(recipe.seed + 200000)
    done, updates, best, history, mu = 0, 0, None, [], None
    if initial:
        state = checkpoint(*initial)
        model.load_state_dict(extract_state(state))
        if "rng" in state and isinstance(state["rng"], tuple):
            restore_rng(state["rng"], device)
        elif "rng" in state:
            old = state["rng"]
            cuda = old.get("cuda")
            restore_rng((old["python"], old["numpy"], old.get("torch", old.get("cpu")),
                         cuda[0] if cuda and torch.device(device).type == "cuda" else None), device)
    if orders is not None:
        validate_orders(orders, len(train_data), recipe.epochs)
    elif recipe.sampler in {"private-randperm", "key32"}:
        orders = orders_for(len(train_data), recipe.epochs, recipe.seed, recipe.sampler)
    elif recipe.sampler == "native-loader-stream":
        orders = orders_for(len(train_data), recipe.epochs, recipe.seed, recipe.sampler, torch.get_rng_state())

    if isinstance(order_proof, list):
        order_proof = {"encoding": "index", "sha256_le_int64": order_proof}
    if order_proof is not None and (order_proof["encoding"] not in {"raw", "index"} or
                                    len(order_proof["sha256_le_int64"]) != recipe.epochs):
        raise ValueError("Expected one index or raw order hash for every epoch")
    caches = {split: {"manifest_sha256": digest(cache.root / "manifest.json"),
                      "source": cache.meta["source"], "rows": len(cache)}
              for split, cache in (("train", train_data), ("validation", validation))}
    order_identity = hashlib.sha256(np.asarray(orders, dtype="<i8").tobytes()).hexdigest() if orders is not None else None
    run_identity = {"recipe": recipe.identity(), "caches": caches,
                    "initial_sha256": initial[1] if initial else None,
                    "device_type": torch.device(device).type,
                    "order_identity": order_identity, "order_proof": order_proof}
    if resume:
        state = checkpoint(*resume)
        check_recovery(state, run_identity)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sch.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], device)
        train_generator.set_state(state["train_generator"])
        val_generator.set_state(state["val_generator"])
        done, updates, best, history, mu = (state[k] for k in ("epoch", "updates", "best", "history", "atomref"))
        if done >= recipe.epochs or updates != done * batches:
            raise ValueError("Recovery cursor is finished or malformed")
        require_role(best, "best")
        if best["identity"] != run_identity or not 1 <= best["epoch"] <= done:
            raise ValueError("Recovered Best does not belong to the recovery cursor")
        best_path = output / "best.pt"
        if not best_path.is_file() or digest(best_path) != state["best_sha256"]:
            atomic_checkpoint(best_path, best)
    else:
        if recipe.mode == "atomref":
            frozen = make_loader(adapter, train_data, recipe, torch.Generator().manual_seed(0), smoke=smoke)
            c_all, y_all = [], []
            for _, _, fractions, ids in frozen:
                c_all.extend(fractions)
                y_all.extend(x[2] for x in ids)
            mu, _ = fit_reference(np.asarray(c_all), np.asarray(y_all))
        atomic_checkpoint(output / "initial.pt", tag({"model": model_state(model),
                          "rng": rng_state(device), "identity": run_identity, "epoch": 0}, "initial"))

    sampler = RandomSampler(train_data) if orders is None else []
    train_loader = make_loader(adapter, train_data, recipe, train_generator, sampler=sampler, smoke=smoke)
    val_loader = make_loader(adapter, validation, recipe, val_generator, smoke=smoke)
    for epoch in range(done, recipe.epochs):
        if orders is None:
            local = torch.Generator().set_state(torch.get_rng_state())
            first = int(torch.empty((), dtype=torch.int64).random_(generator=local))
            expected = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(first)).tolist()
        else:
            expected = orders[epoch].tolist()
            sampler[:] = expected
        expected_raw = [int(train_data.rows[i]["raw_index"]) for i in expected]
        order_sha = hashlib.sha256(np.asarray(expected, dtype="<i8").tobytes()).hexdigest()
        if order_proof is not None:
            values = expected_raw if order_proof["encoding"] == "raw" else expected
            actual = hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
            if actual != order_proof["sha256_le_int64"][epoch]:
                raise ValueError(f"Archived sampler hash differs at epoch {epoch}")
        if recipe.sampler == "key32":
            train_generator.manual_seed(loader_seed("dataloader", recipe.seed, epoch))
            val_generator.manual_seed(loader_seed("dataloader", recipe.seed, epoch))
        model.train()
        total = auxiliary = 0.
        seen = []
        for inputs, y, c, ids in train_loader:
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            pred = adapter.predict(model, inputs, device)
            loss, aux, on_scale = objective(adapter, pred, y, c, recipe.mode, recipe.weight,
                                             recipe.control_seed, updates, mu, [x[2] for x in ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training objective")
            loss.backward()
            opt.step()
            sch.step()
            updates += 1
            mean_loss = adapter.loss(on_scale.detach(), y)
            total += float(mean_loss) * len(y)
            auxiliary += float(aux.detach()) * len(y)
            seen.extend(x[1] for x in ids)
        if seen != expected_raw:
            raise ValueError("Training sampler and emitted data identities disagree")
        val = predict_split(adapter, model, val_loader, device, mu, selection=True)
        error = val["prediction"] - val["target"]
        if recipe.key == "jarvis-formation":
            mae = sum(float(np.abs(val["prediction"][i:i+recipe.batch].astype(np.float32)
                                   - val["target"][i:i+recipe.batch].astype(np.float32)).mean())
                      * len(error[i:i+recipe.batch])
                      for i in range(0, len(error), recipe.batch)) / len(error)
        else:
            mae = float(np.abs(error).mean())
        if not np.isfinite(error).all():
            raise FloatingPointError("Nonfinite validation error")
        state = {"model": model_state(model), "epoch": epoch + 1, "atomref": mu,
                 "validation_mae": mae, "identity": run_identity}
        if best is None or mae < best["validation_mae"]:
            best = tag({**state, "selection_rule": "earliest_minimum_validation_mae"}, "best")
            atomic_checkpoint(output / "best.pt", best)
        history.append({"epoch": epoch + 1, "updates": updates, "train_base": total / len(seen),
                        "auxiliary": auxiliary / len(seen), "validation_mae": mae,
                        "validation_rmse": float(np.sqrt(np.square(error).mean())),
                        "lr": sch.get_last_lr()[0], "order_sha256": order_sha})
        recovery = tag({**state, "optimizer": opt.state_dict(), "scheduler": sch.state_dict(),
                    "rng": rng_state(device), "updates": updates, "history": history, "best": best,
                    "best_sha256": digest(output / "best.pt"),
                    "train_generator": train_generator.get_state(), "val_generator": val_generator.get_state()},
                    "recovery")
        atomic_checkpoint(output / "recovery.pt", recovery)
        print(history[-1], flush=True)
        if stop_path is not None and Path(stop_path).exists() and epoch + 1 < recipe.epochs:
            return {"status": "PAUSED", "updates": updates, "recovery_sha256": digest(output / "recovery.pt")}
    atomic_checkpoint(output / "last.pt", tag(state, "last"))
    return {"status": "COMPLETE", "updates": updates, "best_epoch": best["epoch"],
            "best_sha256": digest(output / "best.pt"), "last_sha256": digest(output / "last.pt"),
            "history": history, "recovery_sha256": digest(output / "recovery.pt")}


def calibrate(adapter, recipe, data, plan, device, *, smoke=False):
    check_cache(data, recipe, "train", smoke)
    model = adapter.model(device)
    model.eval()
    result = []
    params = tuple(p for p in model.parameters() if p.requires_grad)
    for ref in plan["references"]:
        model.load_state_dict(extract_state(checkpoint(ref["checkpoint"], ref["sha256"])))
        before = model_state(model)
        for entry in ref["batches"]:
            rows = entry["rows"]
            if (not rows or len(rows) > recipe.batch or len(set(rows)) != len(rows)
                    or min(rows) < 0 or max(rows) >= len(data)):
                raise ValueError("Invalid fixed calibration batch")
            expected = [int(data.rows[i]["raw_index"]) for i in rows]
            if expected != entry["raw_indices"]:
                raise ValueError("Fixed calibration raw identities or order differ")
            inputs, y, c, _ = adapter.collate([data[i] for i in rows])
            y = y.to(device)
            pred = adapter.predict(model, inputs, device)
            q = basis(c)
            qs, qr, _ = control_bases(q, entry["control_seed"], entry["step"])
            rank, size = q.shape[1], len(rows)
            if "rank" in entry and rank != entry["rank"]:
                raise ValueError("Frozen calibration rank differs")
            losses = {"base": adapter.loss(pred, y), "chemical": auxiliary_loss(pred, y, q),
                      "random": auxiliary_loss(pred, y, qr), "shuffled": auxiliary_loss(pred, y, qs)}
            if recipe.arm == "N1":
                losses["rms"] = rms_loss(pred, y, q)
            last = next(reversed(losses))
            norms = {key: grad_norm(loss, params, last=key == last,
                                    expected_zero=key != "base" and size == rank)
                     for key, loss in losses.items()}
            result.append({"reference_seed": ref["seed"], "step": entry["step"], "rank": rank,
                           "size": size, "norm": norms})
        if any(not torch.equal(before[key], value) for key, value in model_state(model).items()):
            raise ValueError("A calibration reference changed in eval mode")
    if not result:
        raise ValueError("No calibration batches")
    sums = {k: math.fsum(r["norm"][k] ** 2 for r in result) for k in result[0]["norm"]}
    if any(not math.isfinite(v) or v <= 0 for v in sums.values()):
        raise ValueError("Degenerate pooled calibration denominator")
    if adapter.name == "alignn":
        pools = {k: math.sqrt(sums[k] / len(result)) for k in ("chemical", "random", "shuffled")}
        pools["MSE"] = math.sqrt(sums["base"] / len(result))
        if any(not .1 <= pools["random"] / pools[k] <= 10 for k in ("chemical", "shuffled")):
            raise ValueError(f"R1 scale range [0.1,10] failed, pooled RMS: {pools}")
        weights = anchoring(pools, tau=.25, cap=.5)["lambda"]
    else:
        ratio = {k: math.sqrt(sums["random"] / sums[k]) for k in sums if k not in {"base", "random"}}
        if any(not .1 <= x <= 10 for x in ratio.values()):
            raise ValueError("Gradient matching exceeds frozen range")
        weights = {k: .5 * v for k, v in ratio.items()} | {"random": .5}
    return {"gradient_squares": sums, "batches": result, "lambda": weights, "updates": 0}
