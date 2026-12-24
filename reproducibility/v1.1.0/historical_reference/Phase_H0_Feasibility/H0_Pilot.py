"""CPU pilot for independent convex hulls on frozen test candidate pools."""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import resource
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, linprog

ROOT = Path('assets/restore/AtomNet')
J = ROOT / 'AtomNet-GC-CNS'
M = ROOT / 'AtomNet-MP-GC-CNS'
C = M / 'CNS10C'
A = ROOT / 'GC-CNS-AtomRef/CNS16C/CNS16C_TEST_PREDICTIONS'
R = ROOT / 'GC-CNS-RMS-CNS/POST-CRED-S3/predictions'
JI = J / 'results/cns7/CNS7_EVALUATION_IDENTITIES.csv'
GEO = ROOT / 'CNS-8B-Audit/phase_geometry_index.json'
MI = C / 'CNS10C_TEST_IDENTITY.json'
MC = M / 'CNS10A_COMPOSITION.npz'
MT = C / 'runtime/TEST_TARGETS.json'
MS = M / 'CNS10A_SPLIT_MANIFEST.json'
METHODS = ('Base', 'Fixed CNS', 'Random', 'GC-CNS', 'Shuffled', 'RMS-CNS', 'AtomRef')
SEEDS = range(204, 209)
TOL = 1e-9


def read(path):
    return json.loads(path.read_text())


def composition(value, dataset):
    delim = ',' if dataset == 'JARVIS-DFT' else '|'
    values = dict(part.split(':') for part in value.split(delim))
    assert all(int(x) > 0 for x in values.values())
    divisor = math.gcd(*(int(x) for x in values.values()))
    return tuple(sorted((element, int(count) // divisor) for element, count in values.items()))


def canon(frame, dataset):
    frame = frame.rename(columns={'sample_id': 'stable_sample_id', 'mp_id': 'jid',
                                  'y_true_archive': 'target', 'y_pred': 'prediction',
                                  'true_formation_energy': 'target',
                                  'predicted_formation_energy': 'prediction'})
    assert frame.raw_index.is_unique and frame.stable_sample_id.is_unique
    assert np.isfinite(frame[['target', 'prediction']]).all().all()
    assert frame.stable_sample_id.str.rsplit(':', n=1).str[-1].tolist() == frame.raw_index.astype(str).tolist()
    if 'energy_unit' in frame:
        assert frame.energy_unit.eq('eV/atom').all()
    frame['comp'] = frame.composition.map(lambda x: composition(x, dataset))
    return frame.set_index('raw_index').sort_index()


def sources(dataset, i, seed):
    if dataset == 'JARVIS-DFT':
        if i < 5:
            return [(f'F{i}', 'best', J / f'results/cns7b/predictions/seed{seed}_F{i}/predictions.csv')]
        if i == 5:
            return [('N1', role, R / f'N1_seed{seed}_{role}/predictions.csv')
                    for role in ('best', 'last')]
        return [('F5', role, A / f'F5_seed{seed}_{role}/predictions.csv')
                for role in ('best', 'last')]
    return [(f'M{i}', role, C / f'predictions/{role}_M{i}_seed{seed}.csv')
            for role in ('best', 'last')] if i < 5 else []


def load_dataset(dataset):
    jarvis = dataset == 'JARVIS-DFT'
    base_arm, _, base_path = sources(dataset, 0, 204)[0]
    base = canon(pd.read_csv(base_path), dataset)
    if jarvis:
        identity = pd.read_csv(JI)
        split_counts = identity.groupby('split').size().to_dict()
        identity = identity[identity.split == 'test'].set_index('raw_index').loc[base.index]
        geo = pd.DataFrame.from_records(row for row in read(GEO) if row['split'] == 'test')
        geo = geo.set_index('raw_index').loc[base.index]
        assert (base.jid == identity.jid).all() and (base.jid == geo.jid).all()
        assert (base.cache_index == identity.cache_index).all()
        assert (geo.sensitivity_keep == identity.sensitivity_keep.astype(bool)).all()
        assert base.comp.tolist() == [tuple(sorted(map(tuple, c))) for c in geo.composition]
        frozen = identity.sensitivity_keep.eq(1)
        keep = frozen & geo.nat.eq(geo.num_sites) & geo.typ.eq('bulk') & geo.func.eq('OptB88vdW') & geo.energy_numeric
        dft = base.target
        identity_path, composition_path, label_path, split_path = JI, GEO, base_path, JI
        balance = ROOT / 'CNS-8C-Balanced-Energy/CNS8C1_PER_TARGET_METRICS.csv'
    else:
        obj = read(MI)
        identity = pd.DataFrame(obj['samples']).set_index('raw_index')
        split = read(MS)
        assert set(split['test_ids']) == set(base.index) == set(identity.index)
        split_counts = {k: len(split[k + '_ids']) for k in ('train', 'validation', 'test')}
        indices = identity.index
        target = pd.DataFrame(read(MT)).set_index('stable_sample_id')
        with np.load(MC, allow_pickle=False) as arrays:
            assert arrays['test_raw_index'].tolist() == indices.tolist()
            assert arrays['test_counts'].tolist() == identity.composition_counts.tolist()
        identity = identity.loc[base.index]
        assert (identity.stable_sample_id == base.stable_sample_id).all()
        assert (identity.mp_id == base.jid).all() and (identity.composition == base.composition).all()
        dft = identity.stable_sample_id.map(target.archive_value)
        frozen = pd.Series(base.index.isin(indices[obj['views']['conservative']]), index=base.index)
        keep = frozen
        identity_path, composition_path, label_path, split_path = MI, MC, MT, MS
        balance = M / 'CNS13A/results/CNS13A_BALANCED_ENERGY_RESULTS.csv'
    assert keep.any() and np.isfinite(dft).all() and balance.is_file()
    inventory, energies = [], {'DFT': dft.loc[keep].to_numpy()}
    for seed in SEEDS:
        for i, method in enumerate(METHODS):
            for arm, role, path in sources(dataset, i, seed) or [('', '', None)]:
                available = path is not None and path.is_file()
                if available:
                    frame = canon(pd.read_csv(path, float_precision='round_trip'), dataset)
                    assert frame.index.equals(base.index), path
                    for column in ('stable_sample_id', 'jid', 'comp'):
                        assert frame[column].equals(base[column]), (path, column)
                    assert frame.seed.eq(seed).all() and frame.arm.eq(arm).all(), path
                    tolerance = 2e-7 if jarvis else 1e-12
                    assert np.max(np.abs(frame.target - dft)) <= tolerance, path
                    if 'conservative_keep' in frame:
                        assert frame.conservative_keep.astype(bool).equals(frozen), path
                    if role == 'best' and seed == 204:
                        energies[method] = frame.prediction.loc[keep].to_numpy()
                inventory.append(dict(dataset=dataset, method=method, arm=arm, seed=seed,
                    checkpoint=role, status='aligned' if available else 'not located for this dataset',
                    test_rows=len(base) if available else 0, frozen_view_rows=int(frozen.sum()),
                    eligible_pool_rows=int(keep.sum()) if available else 0, energy_unit='eV/atom',
                    prediction_path=str(path) if path else '', identity_path=str(identity_path),
                    composition_path=str(composition_path), label_path=str(label_path),
                    split_path=str(split_path), fixed_balance_results=str(balance)))
    assert {'Base', 'GC-CNS'} <= energies.keys()
    return base.loc[keep], energies, inventory, split_counts


def solve(matrix, target, energy):
    options = dict(primal_feasibility_tolerance=TOL, dual_feasibility_tolerance=TOL,
                   threads=1)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected:.*threads',
                                category=OptimizeWarning)
        result = linprog(energy, A_eq=matrix, b_eq=target, bounds=(0, None),
                         method='highs', options=options)
    elapsed = time.perf_counter() - start
    if result.status == 2:
        return None, elapsed
    if not result.success:
        raise RuntimeError(result.message)
    residual = max(float(np.max(np.abs(matrix @ result.x - target))),
                   float(max(0.0, -result.x.min())))
    assert residual <= 2 * TOL
    dual_gap = abs(float(result.eqlin.marginals @ target - result.fun))
    assert dual_gap <= 1e-7
    return (result.fun, result.x, residual, dual_gap), elapsed


def synthetic():
    rows = []
    for name, cols, energy, expected in (
        ('binary_DFT', [[1, 0], [0, 1], [.5, .5], [.5, .5]], [0, 0, -.1, -.4], -.4),
        ('binary_model', [[1, 0], [0, 1], [.5, .5], [.5, .5]], [0, 0, -.5, -.3], -.5),
        ('ternary_mix', [[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [1/3]*3],
         [0, 0, 0, -.6, -.1], -.4),
    ):
        matrix = np.vstack((np.ones(len(cols)), np.array(cols).T))
        target = matrix[:, -1]
        result, elapsed = solve(matrix, target, energy)
        hull, weights, residual, gap = result
        assert abs(hull - expected) <= TOL
        assert np.flatnonzero(weights > TOL).tolist() == {
            'binary_DFT': [3], 'binary_model': [2], 'ternary_mix': [2, 3]}[name]
        rows.append(dict(dataset='synthetic', method=name, candidate_count=len(cols),
                         hull_eV_atom=hull, above_hull_eV_atom=energy[-1]-hull,
                         expected_hull_eV_atom=expected, feasible=True,
                         residual=residual, dual_gap=gap, lp_seconds=elapsed))
    result, elapsed = solve(np.array([[1., 1.], [.5, .5], [.5, .5]]),
                            np.array([1., .6, .4]), [0., -.1])
    assert result is None
    rows.append(dict(dataset='synthetic', method='missing_endpoint_outside_span',
                     candidate_count=2, feasible=False, expected_infeasible=True,
                     lp_seconds=elapsed))
    return rows


def choose(groups, unary, compositions):
    # Deterministic pre-score stratification: arity, endpoint coverage, phase count.
    chosen = []
    for size, complete in itertools.product((2, 3, 4), (True, False)):
        eligible = [s for s, ix in groups.items()
                    if len(s) == size and set(s).issubset(unary) == complete
                    and len({compositions[j] for j in ix}) >= 2]
        eligible.sort(key=lambda s: (len(groups[s]), s))
        if eligible:
            chosen.extend(dict.fromkeys((eligible[len(eligible)//2], eligible[-1])))
    return chosen


def evaluate(dataset, frame, energies):
    groups = defaultdict(list)
    comps = frame.comp.tolist()
    for i, comp in enumerate(comps):
        groups[tuple(e for e, _ in comp)].append(i)
    unary = {s[0] for s in groups if len(s) == 1}
    coverage, selected_rows, rows, candidate_max = [], [], [], 0
    for size in sorted({len(s) for s in groups}):
        keys = [s for s in groups if len(s) == size]
        complete = [s for s in keys if set(s).issubset(unary)]
        coverage.append(dict(arity=size, systems=len(keys), rows=sum(len(groups[s]) for s in keys),
                             complete_systems=len(complete),
                             complete_rows=sum(len(groups[s]) for s in complete)))
    selected = choose(groups, unary, comps)
    raw = frame.index.to_numpy()
    sizes = []
    for system in groups:
        candidates = sorted(j for width in range(1, len(system)+1)
                            for subset in itertools.combinations(system, width)
                            for j in groups.get(subset, ()))
        candidate_max = max(candidate_max, len(candidates))
        sizes.append((len(system), len(candidates)))
        if system not in selected:
            continue
        cs = [dict(comps[j]) for j in candidates]
        n = np.array([sum(c.values()) for c in cs], dtype=float)
        matrix = np.vstack([np.ones(len(cs))] +
                           [np.array([c.get(x, 0) for c in cs]) / n for x in system])
        query = groups[system]
        picks = np.linspace(0, len(query)-1, min(48, len(query)), dtype=int)
        subset_name = '-'.join(system)
        selected_rows.append(dict(system=subset_name, candidates=len(candidates),
                                  targets=len(picks), endpoint_complete=set(system).issubset(unary)))
        pos = {j: k for k, j in enumerate(candidates)}
        for pick in picks:
            j = query[pick]
            b = matrix[:, pos[j]]
            for name, values in energies.items():
                e = values[candidates]
                result, elapsed = solve(matrix, b, e)
                assert result is not None, (dataset, subset_name, raw[j])
                hull, weights, residual, gap = result
                above = float(values[j]-hull)
                assert above >= -2 * TOL
                if name == 'DFT':
                    reference = weights
                regret = max(0., float(e @ reference-hull))
                support = {int(raw[candidates[k]]): float(weights[k])
                           for k in np.flatnonzero(weights > 2*TOL)}
                rows.append(dict(dataset=dataset, system=subset_name, method=name,
                                 seed='' if name=='DFT' else 204, target_raw_index=int(raw[j]),
                                 structure_id=frame.jid.iloc[j], candidate_count=len(candidates),
                                 endpoint_complete=set(system).issubset(unary), feasible=True,
                                 hull_eV_atom=hull, above_hull_eV_atom=max(0., above),
                                 residual=residual, dual_gap=gap, lp_seconds=elapsed,
                                 dft_basis_regret_eV_atom=regret, support=json.dumps(support),
                                 equality_matrix_bytes=matrix.nbytes))
    assert rows
    times = np.array([row['lp_seconds'] for row in rows])
    full_lp = len(frame) * (1 + 5 * (len(energies)-1))
    full_endpoints = sum(x['complete_rows'] for x in coverage if x['arity'] >= 2)
    summary = dict(coverage=coverage, unary_elements=sorted(unary), eligible_rows=len(frame),
                   selected_systems=selected_rows, pilot_solves=len(rows),
                   feasible_fraction=float(np.mean([r['feasible'] for r in rows])),
                   max_residual=max(r['residual'] for r in rows),
                   max_dual_gap=max(r['dual_gap'] for r in rows),
                   changed_strictly=sum(r['dft_basis_regret_eV_atom'] > 1e-7 for r in rows),
                   max_dft_basis_regret_eV_atom=max(r['dft_basis_regret_eV_atom'] for r in rows),
                   lp_total_seconds=float(times.sum()), lp_median_seconds=float(np.median(times)),
                   lp_p95_seconds=float(np.quantile(times,.95)),
                   candidate_max=candidate_max,
                   max_dense_matrix_bytes=max(8*(arity+1)*size for arity,size in sizes),
                   full_sensitivity_lp=full_lp,
                   primary_lp=full_endpoints*(1+5*(len(energies)-1)),
                   full_projection_seconds=[float(full_lp*f(times)) for f in
                       (np.median, lambda x: np.quantile(x,.95))])
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    rows, inventory, summaries = synthetic(), [], {}
    for dataset in ('JARVIS-DFT', 'MP2018'):
        frame, energies, assets, split = load_dataset(dataset)
        results, summary = evaluate(dataset, frame, energies)
        summary['split_rows'] = split
        rows.extend(results)
        inventory.extend(assets)
        summaries[dataset] = summary
    pd.DataFrame(inventory).to_csv(output/'H0_Data_Inventory.csv', index=False)
    pd.DataFrame(rows).to_csv(output/'H0_Pilot_Results.csv', index=False)
    status = dict(status='CONDITIONAL', scope='restricted-candidate-pool convex-hull evaluation',
                  full_database=False, synthetic_passed=4, synthetic_expected_infeasible=1,
                  elapsed_seconds=time.monotonic()-start,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  datasets=summaries)
    (output/'H0_Status.json').write_text(json.dumps(status, indent=2)+'\n')


if __name__ == '__main__':
    main()
