"""Small CPU or CUDA engineering fixture using the actual pinned backbones."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .datasets import digest
from .composition import basis
from .checkpoint_roles import check_inference
from .graph_cache import GraphCache, write_cache
from .train_replay import (calibrate, checkpoint, extract_state, make_loader, objective,
                           predict_split, seed_all, train)


def smoke(adapter, recipe, output, device="cpu"):
    from jarvis.core.atoms import Atoms

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, samples = [], []
    elements = (("Na", "Cl"), ("Li", "F"), ("Mg", "O"))
    labels = (-.2, .41, -1.23, .87, .29, -.46, .23, -.24, -.72, .31, -.4, .09, -.1, .5)
    for i, target in enumerate(labels):
        el = elements[i % len(elements)]
        s = (3.75, 4.2, 4.7, 5.3, 5.9)[i % 5]
        atom = Atoms(lattice_mat=[[s, 0, 0], [0, s+.13, 0], [0, 0, s-.16]],
                     coords=[[0, 0, 0], [.28 + (i % 4)*.039, .35, .30]], elements=list(el),
                     cartesian=False)
        row = {"sample_id": f"fixture-{i}", "raw_index": i,
               "split": "train" if i < 12 else "validation"}
        rows.append(row)
        samples.append((row, atom.to_dict(), target))
    write_cache(adapter, samples, rows, output / "graphs", 4, {"subset": True, "fixture": "NaCl"})
    train_data = GraphCache(output / "graphs", "train")
    val = GraphCache(output / "graphs", "validation")
    recipe = replace(recipe, batch=12, epochs=2, workers=0, sampler="private-randperm",
                     mode="off", weight=0.)
    stop = output / "stop"
    stop.touch()
    baseline = output / "baseline"
    paused = train(adapter, recipe, train_data, val, baseline, device, smoke=True, stop_path=stop)
    assert paused["status"] == "PAUSED" and paused["updates"] == 1
    final = train(adapter, recipe, train_data, val, baseline, device, smoke=True,
                  resume=(baseline / "recovery.pt", paused["recovery_sha256"]))
    assert final["updates"] == 2

    if adapter.name == "alignn":
        # A fixed rank-one control has exactly the same retained constant
        # direction for Chemical, Random and Shuffled. It tests the actual
        # DGL reference-gradient loop without weakening the matching guard.
        # Training and explicit mode-wise backward checks still use rank three.
        cases = [list(range(group, 12, len(elements))) for group in range(len(elements))]
    else:
        cases = [np.roll(np.arange(12), shift).tolist() for shift in (0, 2, 5, 9)]
    fixture_reference = baseline / "initial.pt"
    plan = {"references": [{"seed": recipe.seed, "checkpoint": str(fixture_reference),
                            "sha256": digest(fixture_reference),
                            "batches": [{"rows": rows, "raw_indices": rows,
                                         "control_seed": recipe.control_seed, "step": step}
                                        for step, rows in enumerate(cases)]}]}
    calibrated = calibrate(adapter, recipe, train_data, plan, device, smoke=True)
    weight = calibrated["lambda"]["chemical"]
    chemical_recipe = replace(recipe, mode="chemical", weight=weight)
    chemical = train(adapter, chemical_recipe, train_data, val, output / "chemical", device, smoke=True)
    assert chemical["best_epoch"] == min(chemical["history"], key=lambda x: x["validation_mae"])["epoch"]

    # AtomRef and all four auxiliary backward paths through real-model outputs.
    seed_all(recipe.seed)
    model = adapter.model(device)
    inputs, y, c, identity = adapter.collate([train_data[i] for i in range(12)])
    y = y.to(device)
    pred = adapter.predict(model, inputs, device)
    rank = basis(c).shape[1]
    assert rank < len(y)
    for mode in ("off", "chemical", "random", "shuffled", "rms", "atomref"):
        loss, _, _ = objective(adapter, pred, y, c, mode, weight, recipe.control_seed, 0,
                               np.zeros(118), [x[2] for x in identity])
        grad = torch.autograd.grad(loss, pred, retain_graph=True)[0]
        assert torch.isfinite(grad).all()
    best = checkpoint(output / "chemical/best.pt", chemical["best_sha256"])
    last = checkpoint(output / "chemical/last.pt", chemical["last_sha256"])
    check_inference(best, chemical_recipe, "best")
    check_inference(last, chemical_recipe, "last")
    model.load_state_dict(extract_state(best))
    loader = make_loader(adapter, val, recipe, torch.Generator().manual_seed(1), smoke=True)
    prediction = predict_split(adapter, model, loader, device)
    error = prediction["prediction"] - prediction["target"]
    assert len(error) == 2 and np.isfinite(error).all()
    return {"backbone": adapter.name, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
            "step_counts": [final["updates"], chemical["updates"]],
            "checkpoint_pause_resume": True, "parameters": sum(x.numel() for x in model.parameters()),
            "graphs": len(rows), "training_rank": rank,
            "calibration_ranks": sorted({x["rank"] for x in calibrated["batches"]}),
            "fixed_gradient_lambda": weight,
            "predictions": len(error), "validation_mae_fixture": float(np.abs(error).mean())}
