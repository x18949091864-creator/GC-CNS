"""Resolve public training recipes from the scientific config mirrors."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json

from .datasets import MANIFESTS


ARMS = {
    "jarvis-formation": ("F0", "F1", "F2", "F3", "F4", "F5", "N1"),
    "alignn-formation": ("A0", "A1", "A2", "A3"),
    "mp2018-formation": ("M0", "M1", "M2", "M3", "M4"),
    "jarvis-total": ("E0", "E1"),
    "jarvis-bandgap": ("B0", "B1"),
    "mp2018-bandgap": ("B0", "B1"),
}
MODE = dict(F0="off", F1="chemical", F2="random", F3="chemical", F4="shuffled",
            F5="atomref", N1="rms", A0="off", A1="chemical", A2="random", A3="shuffled",
            M0="off", M1="chemical", M2="random", M3="chemical", M4="shuffled",
            E0="off", E1="chemical", B0="off", B1="chemical")


@dataclass(frozen=True)
class Recipe:
    key: str
    arm: str
    seed: int
    backbone: str
    dataset: str
    task: str
    field: str
    unit: str
    batch: int
    epochs: int
    workers: int
    threads: int
    control_seed: int
    pct_start: float
    mode: str
    weight: float
    sampler: str
    counts: tuple
    frozen_train: str

    def identity(self):
        return asdict(self)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve(root, key, arm, seed):
    if key not in ARMS or arm not in ARMS[key]:
        raise ValueError(f"Unknown experiment arm: {key} {arm}")
    backbone = "alignn" if key.startswith("alignn-") else "atomnet"
    family, task = key.split("-")
    dataset = "jarvis" if backbone == "alignn" else family
    if seed not in range(204, 207 if backbone == "alignn" else 209):
        raise ValueError("Seed outside frozen campaign")
    field = {
        ("jarvis", "formation"): "formation_energy_peratom", ("mp2018", "formation"): "e_form",
        ("jarvis", "total"): "optb88vdw_total_energy", ("jarvis", "bandgap"): "optb88vdw_bandgap",
        ("mp2018", "bandgap"): "gap pbe",
    }[dataset, task]
    train_name = task + "_train"
    if arm == "F5":
        train_name = "atomref_train"
    elif arm == "N1":
        train_name = "rms_train"
    elif dataset == "mp2018" and task == "formation":
        train_name += "_baseline" if arm == "M0" else "_controls"
    cfg = Path("configs", family, train_name + ".json")
    frozen = load_json(root / cfg)
    calibration = load_json(root / "configs" / family /
                            (("rms" if arm == "N1" else task) + "_calibration.json"))
    mode = MODE[arm]
    if mode in {"off", "atomref"}:
        weight = 0.
    elif arm in {"F1", "F2", "M1", "M2"}:
        weight = .5
    elif arm == "N1":
        weight = calibration["lambda_rms"]
    elif "lambda_C" in calibration:
        weight = calibration["lambda_C"]
    else:
        weight = calibration["lambda"][mode]
    sampler = {"alignn-formation": "key32", "jarvis-formation": "native-loader-stream",
               "jarvis-total": "native-loader-stream", "mp2018-formation": "native-loader-stream",
               "jarvis-bandgap": "private-randperm", "mp2018-bandgap": "private-randperm"}[key]
    counts = (44574, 5570, 5569) if dataset == "jarvis" else (55393, 6923, 6923)
    return Recipe(key, arm, seed, backbone, dataset, task, field, MANIFESTS[dataset][3][field],
                  frozen.get("batch_size", frozen.get("batch", 128)), frozen.get("epochs", 300),
                  0 if backbone == "alignn" else 5, 1 if backbone == "alignn" else 10,
                  20261126 + seed - 204,
                  float(frozen.get("onecycle_pct_start", .01)), mode, float(weight), sampler,
                  counts, cfg.as_posix())
