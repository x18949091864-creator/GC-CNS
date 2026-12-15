"""Portable read-only paper workflows. Formal replay is explicitly planned."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .datasets import MANIFESTS, extract_targets, read_split
from .evaluation import paired_bootstrap

STAGES = {
    "CNS7B": ("AtomNet-GC-CNS", "bash run_cns7.sh launch", "bash run_cns7b.sh launch", ""),
    "CNS9D": ("ALIGNN-GC-CNS", "bash CNS9C/run_cns9c.sh launch", "bash CNS9D/run_cns9d.sh launch",
              "python -m CNS9C.engine --arm {arm} --seed {seed}"),
    "CNS10C": ("AtomNet-MP-GC-CNS", "bash run_cns10b_m0.sh launch\n# After all M0 runs are certified:\nbash run_cns10b_aux.sh launch",
               "bash CNS10C/run_cns10c.sh launch", ""),
    "CNS15F": ("GC-CNS-Total-Energy", "bash CNS15E/run_cns15e.sh launch", "bash CNS15F/run_cns15f.sh launch",
               "python CNS15E/pilot.py train {arm} {seed}"),
    "CNS16C": ("GC-CNS-AtomRef", "bash CNS16B/run_cns16b.sh launch", "bash CNS16C/run_cns16c.sh launch",
               "python CNS16B/train_f5.py train {arm} {seed}"),
    "POST-CRED-S3": ("GC-CNS-RMS-CNS/POST-CRED-S2", "bash run_s2_v2.sh launch",
                    "Read POST-CRED-S3/official.py and the official queue receipt", ""),
    "CNS17F-JARVIS": ("GC-CNS-Bandgap", "bash run_cns17e.sh launch", "bash CNS17F/run_cns17f.sh",
                     "python full17e.py train JARVIS {arm} {seed}"),
    "CNS17F-MP": ("GC-CNS-Bandgap", "bash run_cns17e.sh launch", "bash CNS17F/run_cns17f.sh",
                     "python full17e.py train MP {arm} {seed}"),
}


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def prepare(args):
    expected, member, ident, fields = MANIFESTS[args.dataset]
    if args.field not in fields:
        raise SystemExit("Target field does not match this frozen dataset")
    split = [r for r in read_split(args.root/"data"/f"{args.dataset}_split.csv")
             if r["split"] in args.split]
    rows = extract_targets(args.archive, member, ident, args.field, split, expected)
    with args.output.open("x", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])+["unit"])
        writer.writeheader()
        writer.writerows({**r,"unit":fields[args.field]} for r in rows)
    print(f"Bound {len(rows)} targets in {fields[args.field]}")


def score(args):
    with np.load(args.bundle, allow_pickle=False) as bundle:
        target, pred = [bundle[k] for k in ("target","prediction")]
        stable = bundle["stable_ids"]
        if stable.ndim != 1 or len(set(stable)) != len(stable):
            raise ValueError("Expected one unique stable ID per test sample")
        if pred.shape != (2,len(bundle["seeds"]),len(stable)) or target.shape!=(len(stable),):
            raise ValueError("Expected shape (two arms, seeds, stable rows) for prediction")
        error = pred.astype(np.float64)-target.astype(np.float64)
        result = paired_bootstrap(np.abs(error[0]), np.abs(error[1]), bundle["composition"])
        result["rmse_by_arm_seed"] = np.sqrt(np.square(error).mean(2)).tolist()
    print(json.dumps(result, indent=2))


def paper(args):
    table = records(args.root/"results/reference/formal_gates.csv")
    if len(table) != 14:
        raise ValueError("Expected the 14 frozen official gates")
    for row in table:
        passes = (float(row["relative_improvement_pct"]) >= float(row["gate_threshold_pct"])
                  and int(row["wins"]) >= int(row["gate_min_wins"]))
        if ("PASS" if passes else "FAIL") != row["frozen_gate"]:
            raise ValueError(f"Frozen gate verification failed: {row}")
    report = args.root/"results/reference/main_results.csv"
    output = report.read_text(encoding="utf8")
    if args.output:
        with args.output.open("x",encoding="utf8",newline="") as file:
            file.write(output)
    print("Validated 14 frozen gates.")
    print(output,end="")


def plan(args):
    registered=[r for r in records(args.root/"EXPERIMENT_REGISTRY.csv")
                if r["stage"] == args.stage and
                (args.seed is None or int(r["seed"])==args.seed)
                and (args.arm is None or r["arm"]==args.arm)]
    if not registered:
        raise ValueError("That stage, arm and seed did not occur in the paper registry")
    d, train, test, single = STAGES[args.stage]
    print(f"Historical working directory under FROZEN_ROOT: {d}")
    if args.seed is not None and args.arm is not None:
        if single:
            print("Single-run entry (requires the original authorized inputs and resources):")
            print(single.format(arm=args.arm, seed=args.seed))
        else:
            print("Historical single-run dispatch stays inside the frozen queue; see the stage protocol.")
    print("Historical multi-seed queue (launch only on an isolated restored workspace):")
    print(train)
    print("Historical test entry (only in the original bound environment):")
    print(test)
    for r in registered:
        print(r["arm"],r["seed"],r["config"],r["checkpoint_sha256"])


def main():
    top = argparse.ArgumentParser(description=__doc__)
    top.add_argument("--root",type=Path,default=Path.cwd())
    subs=top.add_subparsers(required=True)
    p=subs.add_parser("prepare")
    p.add_argument("--dataset",choices=MANIFESTS,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--field",required=True)
    p.add_argument("--split",choices=("train","validation","test"),nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.set_defaults(func=prepare)
    p=subs.add_parser("score")
    p.add_argument("bundle",type=Path)
    p.set_defaults(func=score)
    p=subs.add_parser("paper")
    p.add_argument("--output",type=Path)
    p.set_defaults(func=paper)
    p=subs.add_parser("plan")
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm")
    p.set_defaults(func=plan)
    args=top.parse_args()
    args.func(args)

if __name__=="__main__":
    main()
