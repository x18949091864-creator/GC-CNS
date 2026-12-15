import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gc_cns.checkpoint_roles import check_inference, check_recovery, tag
from gc_cns.emitted_results import summarize
from gc_cns.recipes import resolve

ROOT = Path(__file__).resolve().parents[1]


class V3Interfaces(unittest.TestCase):
    def test_role_validation(self):
        recipe = resolve(ROOT, "jarvis-formation", "F3", 204)
        lineage = {"recipe": recipe.identity(), "caches": {
            "train": {"manifest_sha256": "a"*64},
            "validation": {"manifest_sha256": "b"*64}}}
        state = {"epoch": 14, "validation_mae": .12, "identity": lineage,
                 "selection_rule": "earliest_minimum_validation_mae"}
        check_inference(tag(state, "best"), recipe, "best")
        check_inference(tag({**state, "epoch": 300}, "last"), recipe, "last")
        with self.assertRaisesRegex(ValueError, "Expected a V3 last"):
            check_inference(tag(state, "best"), recipe, "last", archived=True)
        with self.assertRaisesRegex(ValueError, "epoch"):
            check_inference(tag(state, "last"), recipe, "last")
        with self.assertRaisesRegex(ValueError, "lineage"):
            broken = {"recipe": recipe.identity(), "caches": {"train": lineage["caches"]["train"]}}
            check_inference(tag({**state, "identity": broken}, "best"), recipe, "best")
        with self.assertRaisesRegex(ValueError, "Legacy"):
            check_inference({}, recipe, "best")
        check_inference({}, recipe, "best", archived=True)
        recovered = tag(state, "recovery")
        check_recovery(recovered, lineage)
        with self.assertRaisesRegex(ValueError, "train/validation cache"):
            different_val = {**lineage, "caches": {**lineage["caches"], "validation": {"manifest_sha256": "c"*64}}}
            check_recovery(recovered, different_val)

    def write_npz(self, root, arm, seed, pred, *, invert=False, target_change=False):
        recipe = resolve(ROOT, "jarvis-formation", arm, seed)
        receipt = {"recipe": recipe.identity(), "unit": recipe.unit, "checkpoint_role": "best",
                   "checkpoint_sha256": hashlib.sha256(f"{arm}/{seed}".encode()).hexdigest()}
        y = np.array([0., 1., -1.])
        if target_change:
            y[0] = .5
        p = np.asarray(pred)
        c = np.zeros((3, 118))
        c[0, :2], c[1, :2], c[2, 1] = (.5, .5), (.5, .5), 1.
        order = np.array([2, 0, 1]) if invert else slice(None)
        path = root / f"{arm}-{seed}.npz"
        extra = {}
        if arm == "F3":
            receipt.update(schema="gc-cns-prediction-v3", split="validation")
            extra["atom_count"] = np.array([2, 4, 3])[order]
        np.savez(path, receipt=np.asarray(json.dumps(receipt)), target=y[order], prediction=p[order],
                 fractions=c[order], signed_error=(p-y)[order], raw_index=np.array([4, 1, 9])[order],
                 sample_id=np.array(["a", "b", "c"])[order], **extra)
        return path

    def test_npz_paired_statistics_and_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            left = [self.write_npz(root, "F0", i, [.25, 1.25, -.75]) for i in (204, 205)]
            right = [self.write_npz(root, "F3", i, [0., 1., -1.], invert=True) for i in (204, 205)]
            result = summarize(left, right, draws=32)
            self.assertEqual(result["composition_clusters"], 2)
            for metric in ("MAE", "RMSE"):
                summary = result["summary"][metric]
                self.assertEqual(summary["candidate_wins"], 2)
                self.assertEqual(summary["control"], {"mean": .25, "sample_sd": 0.})
                np.testing.assert_allclose(summary["bootstrap_95"]["absolute"], [.25, .25])
            wrong = self.write_npz(root, "F3", 205, [0., 1., -1.], target_change=True)
            with self.assertRaisesRegex(ValueError, "not aligned"):
                summarize(left, [right[0], wrong], draws=8)

    def test_zero_baseline_bootstrap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            left = [self.write_npz(root, "F0", i, [0., 1., -1.]) for i in (204, 205)]
            right = [self.write_npz(root, "F3", i, [.5, 1.5, -.5]) for i in (204, 205)]
            result = summarize(left, right, draws=8)
            for metric in ("MAE", "RMSE"):
                self.assertEqual(result["summary"][metric]["bootstrap_95"]["absolute"], [-.5, -.5])
                self.assertIsNone(result["summary"][metric]["bootstrap_95"]["relative_pct"])
