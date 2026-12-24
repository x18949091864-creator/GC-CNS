"""Rebuild DFT and model hulls independently on H0's frozen test candidate pools."""
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import combinations
import os
import json
import math
from pathlib import Path
import resource
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, t

HERE = Path(__file__).resolve().parent
H0 = HERE.parent / 'Phase_H0_Feasibility'
sys.path.insert(0, str(H0))
import H0_Pilot as h0

DATASETS = ('JARVIS-DFT', 'MP2018')
COHORTS = ('all_test', 'endpoint_complete_multinary', 'exclude_self_feasible')
STABLE = 1e-6
NEAR = .05
FACE_TOL = 1e-7
WEIGHT_TOL = 2 * h0.TOL
THRESHOLDS = {'stable': STABLE, 'near_hull': NEAR}
SCOPE = 'restricted-candidate-pool convex-hull evaluation'


def frozen_inputs(dataset, inventory):
    assets = inventory[(inventory.dataset == dataset) & (inventory.status == 'aligned')
                       & (inventory.checkpoint == 'best')]
    assert not assets.duplicated(['method', 'seed']).any()
    assert {'Base', 'GC-CNS'} <= set(assets.method)
    if dataset == DATASETS[0]:
        identities = pd.read_csv(h0.JI).query('split == "test"').set_index('raw_index')
        metadata = pd.DataFrame.from_records(r for r in h0.read(h0.GEO)
                                              if r['split'] == 'test').set_index('raw_index')
        keep = (identities.sensitivity_keep.eq(1) & metadata.nat.eq(metadata.num_sites)
                & metadata.typ.eq('bulk') & metadata.func.eq('OptB88vdW')
                & metadata.energy_numeric)
        raw = sorted(keep.index[keep])
        id_col = 'sample_id'
        label = pd.read_csv(assets.iloc[0].label_path).set_index('raw_index').loc[raw]
        frame = label[['jid', 'sample_id', 'composition']].rename(
            columns={'sample_id': 'stable_sample_id', 'jid': 'structure_id'})
        dft = label.target.to_numpy()
        prediction_col = dict(zip(h0.METHODS, ['prediction'] * 6 + ['predicted_formation_energy']))
    else:
        obj = h0.read(h0.MI)
        ids = pd.DataFrame(obj['samples']).iloc[obj['views']['conservative']]
        frame = ids.set_index('raw_index').sort_index().rename(columns={'mp_id': 'structure_id'})
        id_col = 'stable_sample_id'
        labels = pd.DataFrame(h0.read(h0.MT)).set_index('stable_sample_id')
        dft = labels.loc[frame.stable_sample_id, 'archive_value'].to_numpy()
        prediction_col = dict.fromkeys(h0.METHODS, 'y_pred')
    jobs = [('DFT', None)]
    energies = [dft]
    for asset in assets.itertuples(index=False):
        prediction = pd.read_csv(asset.prediction_path, float_precision='round_trip').set_index(
            'raw_index', verify_integrity=True).loc[frame.index]
        pred_id = 'stable_sample_id' if asset.method == 'AtomRef' else id_col
        assert prediction[pred_id].equals(frame.stable_sample_id), asset.prediction_path
        assert prediction.seed.eq(asset.seed).all() and prediction.arm.eq(asset.arm).all()
        assert len(frame) == asset.eligible_pool_rows
        jobs.append((asset.method, int(asset.seed)))
        energies.append(prediction[prediction_col[asset.method]].to_numpy())
    result = np.stack(energies, axis=1)
    assert np.isfinite(result).all()
    comps = [h0.composition(c, dataset) for c in frame.composition]
    return frame, comps, jobs, result


class Solver:
    def __init__(self):
        self.calls = defaultdict(int)
        self.seconds = defaultdict(float)
        self.max_residual = 0.0
        self.max_gap = 0.0

    def lp(self, matrix, b, e, purpose):
        result, elapsed = h0.solve(matrix, b, e)
        self.calls[purpose] += 1
        self.seconds[purpose] += elapsed
        if result is not None:
            self.max_residual = max(self.max_residual, result[2])
            self.max_gap = max(self.max_gap, result[3])
        return result

    def reconstruction(self, matrix, b, energy, same, other_feasible):
        if other_feasible:
            result = self.lp(matrix, b, energy, 'independent_hull')
            if result is None:
                raise RuntimeError('Target is present but candidate LP was infeasible')
            return result[0], result[1]
        # If no balance is possible using other compositions alone, any positive
        # total weight on them would itself give such a balance after normalization.
        best = same[np.argmin(energy[same])]
        weights = np.zeros(len(energy))
        weights[best] = 1.
        return energy[best], weights


def geometry(comps):
    groups = defaultdict(list)
    for i, comp in enumerate(comps):
        groups[tuple(e for e, _ in comp)].append(i)
    return groups


def evaluate(dataset, frame, comps, jobs, energies, writer):
    solve = Solver()
    groups = geometry(comps)
    unary = {s[0] for s in groups if len(s) == 1}
    present = {x for s in groups for x in s}
    n, p = energies.shape
    hull = np.empty_like(energies)
    changed_support = np.zeros((n, p), dtype=bool)
    dft_suboptimal = np.zeros_like(changed_support)
    faces_disjoint = np.zeros_like(changed_support)
    regret = np.zeros_like(energies)
    coverage = []
    candidates_by_system = {}

    for system, targets in sorted(groups.items()):
        candidates = np.array(sorted(j for width in range(1, len(system)+1)
                                     for key in combinations(system, width)
                                     for j in groups.get(key, ())))
        candidates_by_system[system] = candidates
        e = energies[candidates]
        within = defaultdict(list)
        for k, j in enumerate(candidates):
            within[comps[j]].append(k)
        counts = [dict(comps[j]) for j in candidates]
        totals = np.array([sum(c.values()) for c in counts])
        matrix = np.vstack([np.ones(len(candidates))] +
                           [np.array([c.get(x, 0) for c in counts])/totals for x in system])
        name = '-'.join(system)
        target_comps = defaultdict(list)
        for j in targets:
            target_comps[comps[j]].append(j)
        missing = sorted(set(system) - unary)
        for composition, query in target_comps.items():
            same = np.array(within[composition])
            b = matrix[:, same[0]]
            other = np.ones(len(candidates), dtype=bool)
            other[same] = False
            other_feasible = (other.any() and solve.lp(
                matrix[:, other], b, np.zeros(int(other.sum())), 'other_composition_feasibility')
                is not None)
            self_excludable = len(same) >= 2 or other_feasible
            for j in query:
                coverage.append(dict(row=j, system=name, arity=len(system),
                                     candidate_count=len(candidates), distinct_compositions=len(within),
                                     same_composition_count=len(same), endpoint_complete=not missing,
                                     missing_endpoints='|'.join(missing), exclude_self_feasible=self_excludable,
                                     other_composition_feasible=other_feasible))
            h, a = solve.reconstruction(matrix, b, e[:, 0], same, other_feasible)
            hull[query, 0] = h
            dft_support = a > WEIGHT_TOL
            for col in range(1, p):
                prediction = e[:, col]
                h_model, w = solve.reconstruction(matrix, b, prediction, same, other_feasible)
                hull[query, col] = h_model
                changed_support[query, col] = not np.array_equal(dft_support, w > WEIGHT_TOL)
                regret[query, col] = max(0., float(a @ prediction - h_model))
                dft_suboptimal[query, col] = regret[query[0], col] > FACE_TOL
                if not dft_suboptimal[query[0], col] or w @ e[:, 0] - h <= FACE_TOL:
                    continue
                # The sum of the two nonnegative optimality gaps is zero iff
                # the optimal faces intersect. Centering reduces cancellation.
                combined = (e[:, 0]-h) + (prediction-h_model)
                min_gap, _ = solve.reconstruction(matrix, b, combined, same, other_feasible)
                faces_disjoint[query, col] = min_gap > FACE_TOL

    delta = energies - hull
    if not np.isfinite(delta).all() or delta.min() < -2*h0.TOL:
        raise RuntimeError(f'Invalid energy above hull: {dataset} {delta.min()}')
    above = np.maximum(0., delta)
    cover = pd.DataFrame(coverage).sort_values('row').reset_index(drop=True)
    assert cover.row.tolist() == list(range(n))
    for j, record in enumerate(cover.itertuples(index=False)):
        raw = frame.index[j]
        identifier = frame.iloc[j]
        for col, (method, seed) in enumerate(jobs):
            writer.writerow((dataset, raw, identifier.stable_sample_id, identifier.structure_id,
                identifier.composition, record.system, record.arity, record.candidate_count,
                record.distinct_compositions, record.same_composition_count, record.endpoint_complete,
                record.missing_endpoints, record.exclude_self_feasible, record.other_composition_feasible,
                method, seed, energies[j, col], hull[j, col], above[j, col], above[j, 0],
                above[j, col]-above[j, 0], above[j, col] <= STABLE, above[j, col] <= NEAR,
                changed_support[j, col] if col else '', regret[j, col] if col else '',
                dft_suboptimal[j, col] if col else '', faces_disjoint[j, col] if col else ''))
    info = dict(rows=n, methods=sorted({m for m, s in jobs if s is not None}),
                job_count=p-1, dft_reconstructions=1, lp_calls=dict(solve.calls),
                lp_seconds=dict(solve.seconds), max_composition_residual=solve.max_residual,
                max_duality_gap=solve.max_gap, elements=len(present),
                missing_unary_endpoints=sorted(present-unary), present_unary_endpoints=sorted(unary))
    flags = (changed_support, regret, dft_suboptimal, faces_disjoint)
    return cover, above, flags, candidates_by_system, info


def masks(cover):
    return dict(zip(COHORTS, (
        np.ones(len(cover), dtype=bool),
        (cover.endpoint_complete & cover.arity.gt(1)).to_numpy(),
        cover.exclude_self_feasible.to_numpy())))


def coverage_rows(dataset, cover, candidates, status):
    rows = []
    slices = {'all': cover, **{f'arity_{k}': v for k, v in cover.groupby('arity')}}
    slices.update({f'cohort_{key}': cover[mask] for key, mask in masks(cover).items()})
    for label, subset in slices.items():
        parent = np.arange(len(cover))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        systems = subset.system.unique()
        lookup = { '-'.join(s): values for s, values in candidates.items()}
        for name in systems:
            indices = lookup[name]
            r = root(indices[0])
            for j in indices[1:]:
                parent[root(j)] = r
        components = pd.Series([root(j) for j in subset.row]).value_counts()
        rows.append(dict(dataset=dataset, scope=label, structures=len(subset),
                         systems=len(systems), endpoint_complete=int(subset.endpoint_complete.sum()),
                         missing_endpoint_structures=int((~subset.endpoint_complete).sum()),
                         exclude_self_feasible=int(subset.exclude_self_feasible.sum()),
                         other_composition_feasible=int(subset.other_composition_feasible.sum()),
                         polymorph_only_competition=int((subset.exclude_self_feasible &
                                                         ~subset.other_composition_feasible).sum()),
                         forced_zero_self_only=int((~subset.exclude_self_feasible).sum()),
                         single_composition_pool=int(subset.distinct_compositions.eq(1).sum()),
                         candidates_min=int(subset.candidate_count.min()),
                         candidates_median=float(subset.candidate_count.median()),
                         candidates_max=int(subset.candidate_count.max()),
                         candidate_overlap_components=len(components),
                         largest_component_fraction=float(components.max()/len(subset)),
                         unary_elements=len(status['present_unary_endpoints']),
                         elements_in_pool=status['elements'],
                         element_identifier='symbol' if dataset == DATASETS[0] else 'atomic_number',
                         elements_missing_unary='|'.join(status['missing_unary_endpoints'])))
    return rows


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else float('nan')


def classification(truth, scores, threshold):
    dft, model = truth <= threshold, scores <= threshold
    tp = int(np.sum(dft & model))
    fp = int(np.sum(~dft & model))
    tn = int(np.sum(~dft & ~model))
    fn = int(np.sum(dft & ~model))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=safe_ratio(tp,tp+fp),
                recall=safe_ratio(tp,tp+fn), f1=safe_ratio(2*tp,2*tp+fp+fn),
                dft_positive=tp+fn, predicted_positive=tp+fp)


def metrics(dataset, cover, jobs, above, flags):
    reference = above[:, 0]
    seed_rows, class_rows = [], []
    for cohort, take in masks(cover).items():
        truth = reference[take]
        systems, inverse = np.unique(cover.system[take], return_inverse=True)
        group_n = np.bincount(inverse)
        selected = [np.flatnonzero(inverse == i) for i in np.flatnonzero(group_n >= 2)]
        rank_truth = np.where(truth <= STABLE, 0., truth)
        for col, (method, seed) in enumerate(jobs[1:], 1):
            pred = above[take, col]
            error = 1000 * (pred - truth)
            absolute = np.abs(error)
            squared = error**2
            rank_pred = np.where(pred <= STABLE, 0., pred)
            correlations = [kendalltau(rank_truth[idx], rank_pred[idx], variant='b').statistic
                            for idx in selected if np.ptp(rank_truth[idx]) and np.ptp(rank_pred[idx])]
            row = dict(dataset=dataset, cohort=cohort, method=method, seed=seed,
                checkpoint='best', structures=len(truth), systems=len(systems),
                mae_meV_atom=float(absolute.mean()), rmse_meV_atom=float(np.sqrt(squared.mean())),
                macro_mae_meV_atom=float(np.mean(np.bincount(inverse, absolute)/group_n)),
                macro_rmse_meV_atom=float(np.sqrt(np.mean(np.bincount(inverse, squared)/group_n))),
                mean_kendall_tau_b=float(np.mean(correlations)) if correlations else np.nan,
                rank_systems_attempted=len(selected), rank_systems_defined=len(correlations),
                selected_support_changed=int(flags[0][take,col].sum()),
                dft_selected_weights_suboptimal=int(flags[2][take,col].sum()),
                no_common_optimal_weights=int(flags[3][take,col].sum()),
                max_dft_weight_regret_meV_atom=1000*float(flags[1][take,col].max()))
            for label, threshold in THRESHOLDS.items():
                result = classification(truth, pred, threshold)
                class_rows.append(dict(dataset=dataset, cohort=cohort, method=method,
                                       seed=seed, label=label, threshold_eV_atom=threshold,
                                       **result))
                row.update({f'{label}_{k}': v for k,v in result.items()})
            seed_rows.append(row)
    return seed_rows, class_rows


def summarize(seed):
    keys = ['dataset','cohort','method']
    measured = seed.drop(columns=keys+['checkpoint','seed','structures','systems']).columns
    grouped = seed.groupby(keys, sort=False)
    summary = grouped[measured].agg(['mean', 'std'])
    summary.columns = [f'{name}_{stat}' for name,stat in summary.columns]
    summary['seeds'] = grouped.seed.agg(lambda x: '|'.join(str(s) for s in sorted(x)))
    summary['n_seeds'] = grouped.seed.size()
    summary[['structures','systems']] = grouped[['structures','systems']].first()
    return summary.reset_index()


def comparisons(seed):
    output = []
    for (dataset, cohort), block in seed.groupby(['dataset','cohort'], sort=False):
        gc = block[block.method.eq('GC-CNS')].set_index('seed')
        for method in block.method.unique():
            if method == 'GC-CNS':
                continue
            comparator = block[block.method.eq(method)].set_index('seed')
            s = gc.index.intersection(comparator.index).sort_values()
            assert len(s)
            for key, sign in [('mae_meV_atom', 1), ('rmse_meV_atom', 1),
                              ('stable_f1', -1), ('near_hull_f1', -1)]:
                ctl, proj = comparator.loc[s,key], gc.loc[s,key]
                valid = ctl.notna() & proj.notna()
                ctl, proj = ctl[valid], proj[valid]
                deltas = sign*(ctl-proj)
                n = len(deltas)
                mean = deltas.mean()
                sd = deltas.std(ddof=1)
                bound = sd/math.sqrt(n)*t.ppf(.975,n-1) if key == 'mae_meV_atom' and n>1 else np.nan
                relative = safe_ratio(100*mean, ctl.mean()) if sign == 1 else np.nan
                output.append(dict(dataset=dataset, cohort=cohort, comparison='GC-CNS',
                    comparator=method, metric=key, paired_seed_count=n,
                    paired_seeds='|'.join(map(str,deltas.index)), all_common_seeds='|'.join(map(str,s)),
                    comparator_mean=ctl.mean(), gc_cns_mean=proj.mean(), improvement_mean=mean,
                    improvement_sample_sd=sd, ratio_of_means_improvement_pct=relative,
                    ci95_t_lower=mean-bound, ci95_t_upper=mean+bound,
                    interval_scope='descriptive across paired seeds on fixed pool' if key=='mae_meV_atom' else '',
                    positive_seeds=int((deltas>0).sum()), tied_seeds=int((deltas==0).sum()),
                    negative_seeds=int((deltas<0).sum()),
                    per_seed_improvement=json.dumps({str(i): float(v) for i,v in deltas.items()})))
    return pd.DataFrame(output)


PHASE_HEADER = ('dataset','raw_index','stable_sample_id','structure_id','composition','system','arity',
    'candidate_count','distinct_compositions','same_composition_count','endpoint_complete',
    'missing_endpoints','exclude_self_feasible','other_composition_feasible','method','seed',
    'formation_eV_atom','hull_eV_atom','above_hull_eV_atom','dft_above_hull_eV_atom',
    'signed_error_eV_atom','stable','near_hull','selected_support_changed','dft_weight_regret_eV_atom',
    'dft_selected_weights_suboptimal','no_common_optimal_weights')


def run(output):
    start = time.monotonic()
    inventory = pd.read_csv(H0 / 'H0_Data_Inventory.csv')
    seed_rows, class_rows, coverage = [], [], []
    status = dict(status='NUMERICAL_COMPLETE', scope=SCOPE, full_database=False,
                  checkpoint='best', thresholds_eV_atom=THRESHOLDS,
                  optimal_face_tolerance_eV_atom=FACE_TOL, highs_feasibility_tolerance=h0.TOL,
                  timeout_seconds=1800, gpu_training=False, model_inference=False, datasets={})
    path = output/'H1_Phase_Level_Results.csv.gz'
    with gzip.open(path.with_name(path.name+'.tmp'), 'wt', newline='', compresslevel=3) as file:
        writer = csv.writer(file)
        writer.writerow(PHASE_HEADER)
        for dataset in DATASETS:
            dataset_start = time.monotonic()
            frame, comps, jobs, energies = frozen_inputs(dataset, inventory)
            cover, above, flags, candidates, info = evaluate(dataset, frame, comps, jobs, energies, writer)
            new_seed, new_class = metrics(dataset, cover, jobs, above, flags)
            seed_rows.extend(new_seed)
            class_rows.extend(new_class)
            coverage.extend(coverage_rows(dataset, cover, candidates, info))
            info.update(wall_seconds=time.monotonic()-dataset_start,
                        phase_records=len(frame)*len(jobs),
                        method_seeds={m: sorted(s for a,s in jobs if a==m) for m in info['methods']},
                        dft_stable_count=int((above[:,0] <= STABLE).sum()),
                        dft_near_count=int((above[:,0] <= NEAR).sum()))
            status['datasets'][dataset] = info
    path.with_name(path.name+'.tmp').replace(path)
    seed = pd.DataFrame(seed_rows)
    seed.to_csv(output/'H1_Seed_Level_Metrics.csv', index=False)
    summarize(seed).to_csv(output/'H1_Summary_Metrics.csv', index=False)
    comparisons(seed).to_csv(output/'H1_Paired_Comparisons.csv', index=False)
    pd.DataFrame(class_rows).to_csv(output/'H1_Stability_Classification.csv',index=False)
    pd.DataFrame(coverage).to_csv(output/'H1_Coverage_Analysis.csv', index=False)
    status.update(wall_seconds=time.monotonic()-start,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (output/'H1_Status.json').write_text(json.dumps(status, indent=2)+'\n')


COHORT_EN = dict(zip(COHORTS, ('All frozen test phases', 'Endpoint-complete multinary',
                               'Feasible with target excluded')))
COHORT_CN = dict(zip(COHORTS, ('完整冻结测试池', '端点齐全多元目标', '排除目标后可配平')))
SHOW_METHODS = ('Base','GC-CNS','Fixed CNS','Random','Shuffled','RMS-CNS','AtomRef')


def paper_table(output, summary):
    slash = chr(92)
    lines = ['% Requires booktabs. Each cell is mean ± sample SD across five seeds.',
             '% Source: H1_Summary_Metrics.csv. Use UTF-8 for this source file.']
    for dataset in DATASETS:
        lines.extend([r'\begin{table}[t]', r'\centering', r'\small',
                      r'\setlength{\tabcolsep}{4pt}',
                      r'\caption{' + dataset + r' restricted-candidate-pool convex-hull evaluation. '
                      r'All methods use the same frozen test candidate pool and validation-selected checkpoints. '
                      r'Stable and near-hull phases have DFT or predicted distances at most '
                      r'$10^{-3}$ and $50$ meV/atom, respectively. '
                      r'Values are mean $\pm$ sample SD across seeds.}',
                      r'\label{tab:h1-hull-' + dataset.lower() + '}',
                      r'\begin{tabular}{lrrrr}', r'\toprule',
                      r'Method & MAE & RMSE & Stable F1 & Near-hull F1 \\',
                      r' & (meV/atom) & (meV/atom) & & \\',
                      r'\midrule'])
        for cohort in COHORTS:
            subset = summary[(summary.dataset==dataset) & (summary.cohort==cohort)].set_index('method')
            n = int(subset.structures.iloc[0])
            lines.append(r'\multicolumn{5}{l}{\textit{' + f'{COHORT_EN[cohort]} ($n={n:,}$)' +
                         r'}} \\')
            for method in SHOW_METHODS:
                if method not in subset.index:
                    continue
                row = subset.loc[method]
                cells = []
                for key, d in [('mae_meV_atom',2),('rmse_meV_atom',2),('stable_f1',3),('near_hull_f1',3)]:
                    cells.append(f'${row[key+"_mean"]:.{d}f} ' + slash + 'pm '
                                 + f'{row[key+"_std"]:.{d}f}$')
                lines.append(' & '.join([method]+cells) + ' '+slash*2)
            if cohort != COHORTS[-1]:
                lines.append(r'\addlinespace')
        lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
    (output/'H1_Paper_Results_EN.tex').write_text('\n'.join(lines)+'\n')


def paper_figure(output, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'axes.labelsize': 9, 'legend.frameon': False})
    fig, axes = plt.subplots(2,3,figsize=(10.7,6.0), layout='constrained')
    keys = ('mae_meV_atom','stable_f1','near_hull_f1')
    labels = ('Hull-distance MAE (meV/atom)','Stable-phase F1','Near-hull F1 (50 meV/atom)')
    colors = ('#176487','#B64721','#52602A')
    styles = ('o','s','D')
    for i, dataset in enumerate(DATASETS):
        methods = [m for m in SHOW_METHODS if m in set(summary[summary.dataset==dataset].method)]
        for k, (key, label) in enumerate(zip(keys,labels)):
            ax = axes[i,k]
            for j, cohort in enumerate(COHORTS):
                table = (summary[(summary.dataset==dataset)&(summary.cohort==cohort)]
                         .set_index('method').loc[methods])
                kwargs = dict(fmt=styles[j], color=colors[j], capsize=2, ms=4, lw=0.9,
                              label=COHORT_EN[cohort])
                ax.errorbar(table[key+'_mean'], np.arange(len(methods))+(j-1)*.23,
                            xerr=table[key+'_std'], **kwargs)
            ax.set_ylim(len(methods)-.57, -.43)
            ax.set_yticks(range(len(methods)), methods if k==0 else ['']*len(methods))
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#dddddd', lw=.55)
            ax.set_xlabel(label)
            if k == 0:
                ax.set_title(dataset, loc='left', fontweight='bold')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3)
    fig.supxlabel('Restricted-candidate-pool convex-hull evaluation. Points and bars show mean and sample SD across five matched seeds.')
    fig.savefig(output/'H1_Paper_Results_EN.pdf', metadata={
        'Title':'GC-CNS restricted-candidate-pool convex-hull evaluation',
        'Subject':'Energy above hull and stability classification on frozen test candidate pools'})
    plt.close(fig)


def chinese_report(output, summary, paired, coverage, status):
    lines = [
        '# GC-CNS H1 全量受限凸包评价报告', '',
        '**研究范围为 restricted-candidate-pool convex-hull evaluation。** 每套数据的完整冻结测试候选相池用于重构 DFT 和模型凸包。参考标签表示冻结池条件下的 DFT 稳定性。训练、验证和数据库其他竞争相缺少同口径预测，完整数据库凸包超出本实验覆盖。', '',
        '## 数据与算法', '',
        '沿用 H0 的 JARVIS conservative 加 CNS8C 元数据筛选，以及 MP2018 conservative。纳入 H0 已对齐的验证集选优 checkpoint，各方法种子均为 204–208。DFT 与每个模型种子分别独立最小化对应的形成能。目标、同组成多晶型和子体系候选都入池。一元结构使用其各自归档或预测能量，未添加零能锚点。', '',
        '对每个目标进行仅由组成决定的排除目标可行性判定。若存在同组成的其他冻结结构，排除自身后即可配平。否则由其余组成的可行性 LP 判定。若排除整个同组成组后不可行，任何可行分解必定只用同组成组，故取该组独立能量最小值。其余重构使用单线程 HiGHS，容差 1e-9。排除自身可配平是队列条件，三个队列的评价终点均为目标入池的 energy above hull。', '',
        '稳定阈值 0.001 meV/atom。近凸包阈值 50 meV/atom，包含稳定相。两种阈值均按小于等于判定，适用于 DFT 与预测。跨种子汇总用样本标准差。', '',
        '## 全部方法的评价结果', '',
        '表内为种子均值 ± 样本标准差，MAE 与 RMSE 的单位为 meV/atom。逐种子 Precision、Recall、F1 和混淆矩阵见 H1_Stability_Classification.csv。']
    for dataset in DATASETS:
        lines += ['', '### '+dataset]
        for cohort in COHORTS:
            tab = summary[(summary.dataset==dataset)&(summary.cohort==cohort)].set_index('method')
            lines += ['', f'**{COHORT_CN[cohort]}，{int(tab.structures.iloc[0]):,} 个目标。**','',
                      '| 方法 | MAE | RMSE | 稳定 F1 | 近凸包 F1 |',
                      '|---|---:|---:|---:|---:|']
            for method in SHOW_METHODS:
                if method not in tab.index:
                    continue
                row = tab.loc[method]
                cells = [f'{row[k+"_mean"]:.{d}f} ± {row[k+"_std"]:.{d}f}'
                         for k,d in [('mae_meV_atom',3),('rmse_meV_atom',3),
                                     ('stable_f1',4),('near_hull_f1',4)]]
                lines.append('| '+' | '.join([method]+cells)+' |')
    lines += ['', '## 配对种子比较', '',
              '下表的正差值表示 GC-CNS 改善。MAE 改善率按配对种子均值计算，即对照 MAE 均值减去 GC-CNS 均值，再除以对照均值。95% Student t 区间描述固定候选池上的配对种子变化。全部对照和 RMSE、分类 F1 的对比见 H1_Paired_Comparisons.csv。', '',
              '| 数据集 | 队列 | 对照 | MAE 均值差 | 相对改善 | 95% 描述性区间 | 稳定 F1 差 | 近凸包 F1 差 |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for (dataset,cohort,ctl), block in paired.groupby(['dataset','cohort','comparator'],sort=False):
        if ctl not in ['Base','Random','Shuffled']:
            continue
        b = block.set_index('metric')
        x = b.loc['mae_meV_atom']
        lines.append(f'| {dataset} | {COHORT_CN[cohort]} | {ctl} | {x.improvement_mean:+.3f} | '
                     f'{x.ratio_of_means_improvement_pct:+.2f}% | [{x.ci95_t_lower:+.3f}, {x.ci95_t_upper:+.3f}] | '
                     f'{b.loc["stable_f1","improvement_mean"]:+.4f} | '
                     f'{b.loc["near_hull_f1","improvement_mean"]:+.4f} |')
    lines += ['', '## 覆盖、竞争路径和统计边界', '',
              '| 数据集 | 缺一元端点的目标 | 仅自身可行的目标 | 可排除自身 | 可跨计量配平 | 单计量候选池目标 | 最大重叠分量占比 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for x in coverage[coverage.scope.eq('all')].itertuples():
        lines.append(f'| {x.dataset} | {x.missing_endpoint_structures:,} | {x.forced_zero_self_only:,} | '
                     f'{x.exclude_self_feasible:,} | {x.other_composition_feasible:,} | '
                     f'{x.single_composition_pool:,} | {x.largest_component_fraction:.1%} |')
    lines += ['', '| 数据集 | 元数 | 体系数 | 目标数 | 端点齐全 | 排除自身可行 | 跨计量可行 | 候选数中位数 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in coverage[coverage.scope.str.startswith('arity_')].itertuples():
        lines.append(f'| {x.dataset} | {x.scope.split("_")[-1]} | {x.systems:,} | {x.structures:,} | '
                     f'{x.endpoint_complete:,} | {x.exclude_self_feasible:,} | {x.other_composition_feasible:,} | '
                     f'{x.candidates_median:g} |')
    lines += ['', '仅自身可行的结构在两套能量下均被强制判为零距。排除自身可配平还可能只反映同计量多晶型竞争。共享候选相会使多个目标的误差相关。未执行结构独立假设下的置信区间或显著性检验。逐元数覆盖、缺端点元素和候选重叠分量另见 H1_Coverage_Analysis.csv。', '',
              '竞争相支持集合变化会受退化解影响。另报告 DFT 解在模型能量下的次优差，并用 DFT 与模型最优性差值之和的最小值核验共同最优权重是否存在。大于 1e-7 eV/atom 才计为该分辨率下无共同最优权重。计数以目标为单位。同组成目标可以共享同一个最优解。', '']
    for dataset in DATASETS:
        gc = summary[(summary.dataset==dataset)&(summary.cohort=='all_test')&
                     (summary.method=='GC-CNS')].iloc[0]
        lines.append(f'- {dataset} GC-CNS 全池跨种子平均每次有 {gc.selected_support_changed_mean:.1f} 个目标的返回支持集合变化，'
                     f'{gc.dft_selected_weights_suboptimal_mean:.1f} 个目标的 DFT 权重在模型能量下次优，'
                     f'{gc.no_common_optimal_weights_mean:.1f} 个目标的两套最优权重无交集（按上述分辨率判定）。')
    lines += ['', '## 论文解释与运行记录', '']
    for dataset in DATASETS:
        b = paired[(paired.dataset==dataset) & paired.comparator.eq('Base')]
        for key in COHORTS:
            q = b[b.cohort.eq(key)].set_index('metric')
            lines.append(f'- {dataset} {COHORT_CN[key]}，相对 Base 的 MAE 改善为 '
                         f'{q.loc["mae_meV_atom","improvement_mean"]:+.3f} meV/atom，稳定和近凸包 F1 分别变化 '
                         f'{q.loc["stable_f1","improvement_mean"]:+.4f} 和 {q.loc["near_hull_f1","improvement_mean"]:+.4f}。')
    lines += ['', '### 结果解读', '',
              'GC-CNS 在两套数据的三个队列上均降低了相对 Base 的平均 MAE。JARVIS 的 RMSE 同向改善，MP2018 的 RMSE 在三个队列均上升，说明大误差对结论有实质影响。',
              '',
              '全池中 GC-CNS 的平均 MAE 低于 Random 和 Shuffled。端点齐全的 JARVIS 队列中，GC-CNS 与 Random 的 MAE 接近，Shuffled 的 MAE 和两类 F1 均更好。端点齐全的 MP2018 队列中，GC-CNS 的 MAE 低于两个对照，RMSE 高于两个对照。全池相对 Base 的稳定和近凸包 F1 微升，但端点齐全的 JARVIS 稳定 F1 下降，MP2018 同指标近似持平。覆盖更严格的结果适合与全池结果并列呈现。',
              '',
              '全池相对 Base 的配对种子 MAE 区间均跨零。MP2018 相对 Random 的全池和排除自身可配平队列的描述性区间均为正，后一个队列是前者的子集。区间刻画固定相池上的种子变化，没有涵盖候选池抽样或改变带来的不确定性。']
    lines += ['', '论文可将这一实验用于报告从形成能到相对稳定性的传递是否依方法、数据集和队列而变化。应同时展示全池和覆盖受限队列，披露平凡零距结构及对照差异。参考分类基于 DFT 和冻结候选范围，实验稳定性无法由这些结果验证。', '',
              f'数值阶段用时 {status["wall_seconds"]:.1f} 秒，峰值 RSS {status["peak_rss_mib"]:.1f} MiB。'
              '无 GPU 训练、模型推理、外部数据访问或依赖安装。', '']
    lines += ['## 复现', '',
              '使用冻结的 H0 输入清单和既有 Python 环境，在 H1 目录运行以下命令。可用 --output 指定另一输出目录。', '',
              '```bash',
              'env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
              'timeout -k 10s 1800s conda-prefix/envs/atomnet/bin/python -B H1_Full_Evaluation.py',
              '```', '']
    (output/'H1_Full_Evaluation_Report_CN.md').write_text('\n'.join(lines))


def publication(output):
    status_path = output/'H1_Status.json'
    status = h0.read(status_path)
    summary = pd.read_csv(output/'H1_Summary_Metrics.csv')
    paired = pd.read_csv(output/'H1_Paired_Comparisons.csv')
    coverage = pd.read_csv(output/'H1_Coverage_Analysis.csv')
    paper_table(output, summary)
    previous_config = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(dir=output) as config:
        os.environ['MPLCONFIGDIR'] = config
        try:
            paper_figure(output, summary)
        finally:
            if previous_config is None:
                del os.environ['MPLCONFIGDIR']
            else:
                os.environ['MPLCONFIGDIR'] = previous_config
    chinese_report(output, summary, paired, coverage, status)
    status['status'] = 'COMPLETE'
    status['deliverables'] = ['H1_Full_Evaluation.py', 'H1_Phase_Level_Results.csv.gz',
        'H1_Seed_Level_Metrics.csv','H1_Summary_Metrics.csv','H1_Paired_Comparisons.csv',
        'H1_Stability_Classification.csv','H1_Coverage_Analysis.csv',
        'H1_Full_Evaluation_Report_CN.md','H1_Status.json','H1_Paper_Results_EN.tex',
        'H1_Paper_Results_EN.pdf']
    status_path.write_text(json.dumps(status, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--publication-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.publication_only:
        run(args.output)
    publication(args.output)
