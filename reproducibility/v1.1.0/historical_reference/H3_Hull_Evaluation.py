"""Independent DFT and model hulls on four nested split-defined candidate pools."""
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
import resource
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Phase_H1_Full_Evaluation'))
import H1_Full_Evaluation as h1

DATASETS=h1.DATASETS
POOLS={'Test':('test',),'Test + Train':('test','train'),
       'Test + Validation':('test','validation'),
       'Test + Train + Validation':('test','train','validation')}
NAMES=tuple(POOLS)
EPS=2*h1.h0.TOL
DIFF=h1.FACE_TOL
H3='Expanded-candidate-pool convex-hull evaluation on held-out test structures'


def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)


def read_energy(dataset):
    pool=pd.read_csv(HERE/f'pool_{dataset}.csv.gz',float_precision='round_trip')
    folder=HERE/'H3_Phase_Predictions'/dataset
    jobs=[('DFT',None)]
    values=[pool.dft_eV_atom.to_numpy()]
    for receipt in sorted(folder.glob('*.csv.json')):
        info=json.loads(receipt.read_text())
        p=Path(info['output'])
        assert info['passed'] and p.stat().st_size==info['csv_bytes']
        v=pd.read_csv(p,usecols=['raw_index','stable_sample_id','prediction_eV_atom'],
                      float_precision='round_trip')
        assert v.raw_index.equals(pool.raw_index) and v.stable_sample_id.equals(pool.stable_sample_id)
        jobs.append((info['method'],info['seed']))
        values.append(v.prediction_eV_atom.to_numpy())
    assert len(jobs)==(36 if dataset==DATASETS[0] else 26)
    assert len(set(jobs))==len(jobs)
    assert all({s for m,s in jobs if m==method}==set(range(204,209)) for method,_ in jobs[1:])
    assert np.isfinite(np.stack(values)).all()
    return pool,jobs,np.stack(values,axis=1)


def system(comp):
    return tuple(e for e,_ in comp)


def composition(encoded):
    return tuple((e,int(n)) for e,n in (part.split(':') for part in encoded.split('|')))


def groups(values,indices):
    out=defaultdict(list)
    for j in indices:
        out[system(values[j])].append(j)
    return out


def pool_hull(dataset,name,pool,jobs,energy,writer,previous_test):
    comps=[composition(c) for c in pool.composition]
    included=np.flatnonzero(pool.split.isin(POOLS[name]))
    target=np.flatnonzero(pool.split.eq('test'))
    query_groups=groups(comps,target)
    bysystem=groups(comps,included)
    unary={s[0] for s in bysystem if len(s)==1}
    n,p=len(target),len(jobs)
    row_index={j:i for i,j in enumerate(target)}
    heights=np.empty((n,p))
    changed=np.zeros((n,p),dtype=bool)
    regret=np.zeros((n,p))
    weights_by_split=np.zeros((n,p,3))
    records=[]
    solver=h1.Solver()
    raw=pool.raw_index.to_numpy()
    split=np.array([('test','train','validation').index(x) for x in pool.split])
    easy=0
    for s,query in query_groups.items():
        candidates=np.array(sorted(j for width in range(1,len(s)+1)
                         for subset in combinations(s,width) for j in bysystem.get(subset,[])))
        e=energy[candidates]
        mapping=defaultdict(list)
        for k,j in enumerate(candidates):
            mapping[comps[j]].append(k)
        c=[dict(comps[j]) for j in candidates]
        sizes=np.array([sum(d.values()) for d in c])
        matrix=np.vstack([np.ones(len(c))]+[np.array([d.get(x,0) for d in c])/sizes for x in s])
        targets_by_comp=defaultdict(list)
        for j in query:
            targets_by_comp[comps[j]].append(j)
        missing=sorted(set(s)-unary)
        for comp,js in targets_by_comp.items():
            same=np.array(mapping[comp])
            b=matrix[:,same[0]]
            other=np.ones(len(c),dtype=bool)
            other[same]=False
            cross=(other.any() and solver.lp(matrix[:,other],b,np.zeros(int(other.sum())),
                                             'other_composition_feasibility') is not None)
            indices=[row_index[j] for j in js]
            easy+=int(not cross)
            for j,i in zip(js,indices):
                records.append(dict(row=i,system='-'.join(s),arity=len(s),candidate_count=len(candidates),
                          distinct_compositions=len(mapping),same_composition_count=len(same),
                          endpoint_complete=not missing, missing_endpoints='|'.join(missing),
                          exclude_self_feasible=len(same)>1 or cross,other_composition_feasible=cross,
                          known_cross_split_duplicate=bool(pool.known_cross_split_duplicate.iloc[j])))
            h,reference=solver.reconstruction(matrix,b,e[:,0],same,cross)
            for col,(method,seed) in enumerate(jobs):
                value,w=(h,reference) if col==0 else solver.reconstruction(matrix,b,e[:,col],same,cross)
                heights[indices,col]=value
                support=w>EPS
                if col:
                    changed[indices,col]=not np.array_equal(support,reference>EPS)
                    regret[indices,col]=max(0.,float(reference@e[:,col]-value))
                weights_by_split[indices,col]=np.bincount(split[candidates],weights=w,minlength=3)
                phases='|'.join(f'{raw[candidates[k]]}:{w[k]:.12g}' for k in np.flatnonzero(support))
                for j,i in zip(js,indices):
                    distance=energy[j,col]-value
                    if distance < -EPS:
                        raise RuntimeError((dataset,name,j,method,seed,distance))
                    reduction=0. if previous_test is None else 1000*(previous_test[i,col]-value)
                    if reduction < -2e-5:
                        raise RuntimeError(('nonmonotone nested hull',dataset,name,j,method,seed,reduction))
                    writer.writerow((dataset,name,raw[j],pool.stable_sample_id.iloc[j],
                        pool.structure_id.iloc[j],pool.composition.iloc[j],'-'.join(s),len(s),
                        method,seed,len(candidates),not missing,len(same)>1 or cross,
                        energy[j,col],value,max(distance,0.),*weights_by_split[i,col],
                        phases,regret[i,col],reduction,reduction>1000*DIFF))
    cover=pd.DataFrame(records).sort_values('row').reset_index(drop=True)
    assert cover.row.tolist()==list(range(n))
    above=np.maximum(0.,energy[target]-heights)
    flags=(changed,regret,regret>DIFF,np.zeros_like(changed))
    seed,classes=h1.metrics(dataset,cover,jobs,above,flags)
    for item in classes:
        item['pool']=name
    job_index={key:i for i,key in enumerate(jobs)}
    for item in seed:
        item['pool']=name
        item.pop('no_common_optimal_weights',None)
        col=job_index[(item['method'],item['seed'])]
        take=h1.masks(cover)[item['cohort']]
        item['mean_train_weight']=float(weights_by_split[take,col,1].mean())
        item['mean_validation_weight']=float(weights_by_split[take,col,2].mean())
        item['hull_strictly_lower_than_test']=int(np.sum(previous_test[take,col]-heights[take,col]>DIFF)
                                                 if previous_test is not None else 0)
    scopes={'all':cover,'multinary':cover[cover.arity.gt(1)],
            **{f'arity_{k}':v for k,v in cover.groupby('arity')}}
    report=[]
    for scope,sub in scopes.items():
        rows=sub.row.to_numpy()
        report.append(dict(dataset=dataset,pool=name,scope=scope,total_pool=len(included),
            train_pool=int(sum(split[included]==1)),validation_pool=int(sum(split[included]==2)),
            test_pool=len(target),unary_elements=len(unary),targets=len(rows),
            systems=sub.system.nunique(),endpoint_complete=int(sub.endpoint_complete.sum()),
            exclude_self_feasible=int(sub.exclude_self_feasible.sum()),
            self_only=int((~sub.exclude_self_feasible).sum()),
            cross_composition_feasible=int(sub.other_composition_feasible.sum()),
            median_candidates=float(sub.candidate_count.median()),
            max_candidates=int(sub.candidate_count.max()),
            known_cross_split_duplicate_targets=int(sub.known_cross_split_duplicate.sum()),
            dft_stable=int(sum(above[rows,0]<=h1.STABLE)),
            dft_near_hull=int(sum(above[rows,0]<=h1.NEAR)),
            mean_dft_train_weight=float(weights_by_split[rows,0,1].mean()),
            mean_dft_validation_weight=float(weights_by_split[rows,0,2].mean())))
    return dict(heights=heights,above=above,cover=cover,seed=seed,classes=classes,
                coverage=report,lp_calls=dict(solver.calls),lp_seconds=dict(solver.seconds),
                max_residual=solver.max_residual,max_duality_gap=solver.max_gap,
                analytical_composition_groups=easy)


def fixed_comparison(dataset,name,jobs,baseline,current,raw):
    rows=[]
    fixed=h1.masks(baseline['cover'])
    y0,y1=baseline['above'],current['above']
    for cohort,mask in fixed.items():
        for col,(method,seed) in enumerate(jobs):
            before,after=y0[mask,col],y1[mask,col]
            e0=1000*(before-y0[mask,0])
            e1=1000*(after-y1[mask,0])
            m0=abs(e0).mean()
            m1=abs(e1).mean()
            f0=h1.classification(y0[mask,0],before,h1.STABLE)['f1']
            f1=h1.classification(y1[mask,0],after,h1.STABLE)['f1']
            nf0=h1.classification(y0[mask,0],before,h1.NEAR)['f1']
            nf1=h1.classification(y1[mask,0],after,h1.NEAR)['f1']
            rows.append(dict(dataset=dataset,pool=name,fixed_h1_cohort=cohort,method=method,seed=seed,
                targets=int(mask.sum()),test_mae_meV_atom=m0,expanded_mae_meV_atom=m1,
                expanded_minus_test_mae_meV_atom=m1-m0,
                test_rmse_meV_atom=float(np.sqrt(np.mean(e0**2))),
                expanded_rmse_meV_atom=float(np.sqrt(np.mean(e1**2))),
                test_stable_f1=f0,expanded_stable_f1=f1,test_near_hull_f1=nf0,expanded_near_hull_f1=nf1,
                test_stable=int(np.sum(before<=h1.STABLE)),expanded_stable=int(np.sum(after<=h1.STABLE)),
                stable_to_unstable=int(np.sum((before<=h1.STABLE)&(after>h1.STABLE))),
                unstable_to_stable=int(np.sum((before>h1.STABLE)&(after<=h1.STABLE))),
                test_near_hull=int(np.sum(before<=h1.NEAR)),expanded_near_hull=int(np.sum(after<=h1.NEAR)),
                near_to_far=int(np.sum((before<=h1.NEAR)&(after>h1.NEAR))),
                far_to_near=int(np.sum((before>h1.NEAR)&(after<=h1.NEAR))),
                strict_lower_hull=int(np.sum(baseline['heights'][mask,col]-current['heights'][mask,col]>DIFF))))
    return rows


HEADER=('dataset','pool','raw_index','stable_sample_id','structure_id','composition','system','arity',
        'method','seed','candidate_count','endpoint_complete','exclude_self_feasible',
        'formation_eV_atom','hull_eV_atom','above_hull_eV_atom','test_weight','train_weight',
        'validation_weight','support_raw_indices_and_weights','dft_basis_regret_eV_atom',
        'hull_lowering_vs_test_meV_atom','strictly_lower_hull_vs_test')


def numerical(dataset):
    folder=HERE/'hulls'/dataset
    folder.mkdir(parents=True,exist_ok=True)
    pool,jobs,e=read_energy(dataset)
    test_raw=pool[pool.split.eq('test')].raw_index.to_numpy()
    baseline=None
    overall=[]
    for k,name in enumerate(NAMES):
        start=monotonic()
        base=folder/f'p{k}'
        p=base.with_suffix('.csv.gz')
        done=base.with_suffix('.json')
        arrays=base.with_suffix('.npz')
        if done.exists():
            assert p.is_file() and arrays.is_file()
            info=json.loads(done.read_text())
            if k==0:
                with np.load(arrays,allow_pickle=False) as a:
                    baseline=dict(heights=a['heights'],above=a['above'],
                        cover=pd.read_csv(base.with_suffix('.coverage.csv')))
            overall.append(info)
            continue
        temp=p.with_suffix('.tmp')
        with gzip.open(temp,'wt',newline='',compresslevel=3) as stream:
            writer=csv.writer(stream)
            writer.writerow(HEADER)
            result=pool_hull(dataset,name,pool,jobs,e,writer,
                             None if baseline is None else baseline['heights'])
        if k==0:
            baseline=result
            result['cover'].to_csv(base.with_suffix('.coverage.csv'),index=False)
            np.savez_compressed(arrays,heights=result['heights'],above=result['above'])
        else:
            np.savez_compressed(arrays,heights=result['heights'],above=result['above'])
        cross=fixed_comparison(dataset,name,jobs,baseline,result,test_raw)
        temp.replace(p)
        info={key:result[key] for key in ('seed','classes','coverage','lp_calls','lp_seconds','max_residual',
                                          'max_duality_gap','analytical_composition_groups')}
        info.update(pool=name,dataset=dataset,cross=cross,output=str(p),
                    phase_rows=len(test_raw)*len(jobs),seconds=monotonic()-start,
                    peak_cpu_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        # Classification values can be NaN when a denominator does not exist.
        save(done,info)
        overall.append(info)
        print('Hull pool committed',dataset,name,info['seconds'],flush=True)


def publication(summary,paired,cover,cross,resources):
    main=NAMES[-1]
    base_cohort='all_test'
    lines=['# GC-CNS H3 扩展候选相池评价','',H3,'',
        '主结果固定 H1 的留出测试目标，训练竞争相的能量是样本内预测，验证竞争相参与了模型选择。'
        'DFT 标签只表示各冻结相池内的相对稳定性。实验范围不覆盖独立数据库级热力学验证。','',
        '完整输出保留四个候选池和三个队列。跨池比较固定 H1 目标及队列成员。'
        '稳定阈值为 0.001 meV/atom，近凸包阈值为 50 meV/atom（包含稳定相）。'
        '最优相组合变化同时报告返回权重与严格凸包降低，退化权重可有多个最优解。','',
        '## 完整扩展池与 H1 Test 的覆盖','','| 数据集 | 池 | 候选相 | 多元目标端点齐全 | 可排除自身 | 仅自身可行 | DFT 稳定 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        for name in NAMES:
            c=cover[(cover.dataset==ds)&(cover.pool==name)]
            a=c[c.scope=='all'].iloc[0]
            b=c[c.scope=='multinary'].iloc[0]
            lines.append(f'| {ds} | {name} | {a.total_pool:,} | {b.endpoint_complete:,}/{b.targets:,} | '
                         f'{a.exclude_self_feasible:,} | {a.self_only:,} | {a.dft_stable:,} |')
    for ds in DATASETS:
        lines+=['',f'## {ds} 完整扩展池全部测试目标','','| 方法 | MAE (meV/atom) | RMSE (meV/atom) | 稳定 F1 | 近凸包 F1 |',
                '|---|---:|---:|---:|---:|']
        q=summary[(summary.dataset==ds)&(summary.pool==main)&(summary.cohort==base_cohort)]
        for r in q.itertuples():
            lines.append(f'| {r.method} | {r.mae_meV_atom_mean:.3f} ± {r.mae_meV_atom_std:.3f} | '
                         f'{r.rmse_meV_atom_mean:.3f} ± {r.rmse_meV_atom_std:.3f} | '
                         f'{r.stable_f1_mean:.4f} ± {r.stable_f1_std:.4f} | '
                         f'{r.near_hull_f1_mean:.4f} ± {r.near_hull_f1_std:.4f} |')
        p=paired[(paired.dataset==ds)&(paired.pool==main)&(paired.cohort==base_cohort)]
        lines+=['','配对差值的正值表示 GC-CNS 改善。区间只描述固定相池中的配对种子变化。','',
                '| 对照 | MAE 改善 (meV/atom) | 相对改善 | 95% 描述性 t 区间 | 稳定 F1 差 | 近凸包 F1 差 |',
                '|---|---:|---:|---:|---:|---:|']
        for ctl in p.comparator.unique():
            m=p[p.comparator==ctl].set_index('metric')
            r=m.loc['mae_meV_atom']
            lines.append(f'| {ctl} | {r.improvement_mean:+.3f} | {r.ratio_of_means_improvement_pct:+.2f}% | '
                         f'[{r.ci95_t_lower:+.3f}, {r.ci95_t_upper:+.3f}] | '
                         f'{m.loc["stable_f1","improvement_mean"]:+.4f} | '
                         f'{m.loc["near_hull_f1","improvement_mean"]:+.4f} |')
        lines+=['']
        ct=cross[(cross.dataset==ds)&(cross.pool==main)&(cross.fixed_h1_cohort==base_cohort)]
        truth=ct[ct.method=='DFT'].iloc[0]
        gc=ct[ct.method=='GC-CNS']
        a=p[(p.comparator=='Base')&(p.metric=='mae_meV_atom')].iloc[0]
        random=p[(p.comparator=='Random')&(p.metric=='mae_meV_atom')].iloc[0]
        shuffled=p[(p.comparator=='Shuffled')&(p.metric=='mae_meV_atom')].iloc[0]
        base=p[p.comparator=='Base'].set_index('metric')
        interval='跨零' if a.ci95_t_lower<=0<=a.ci95_t_upper else '全为正' if a.ci95_t_lower>0 else '全为负'
        lines.append(f'固定测试目标中，DFT 稳定标签有 {truth.stable_to_unstable:,} 个从稳定转为不稳定。'
                     f'GC-CNS 平均有 {gc.strict_lower_hull.mean():.1f} 个目标的最优竞争能量严格低于 Test 池，'
                     f'阈值为 {DIFF:g} eV/atom。相对于 Base、Random 和 Shuffled，GC-CNS 的平均 MAE 改善分别为 '
                     f'{a.improvement_mean:+.3f}、{random.improvement_mean:+.3f} 和 '
                     f'{shuffled.improvement_mean:+.3f} meV/atom。相对 Base 的区间{interval}，'
                     f'稳定和近凸包 F1 差分别为 {base.loc["stable_f1","improvement_mean"]:+.4f} 和 '
                     f'{base.loc["near_hull_f1","improvement_mean"]:+.4f}。')
    lines+=['','## 论文解释与边界','',
        '扩池使更多低元竞争相和端点进入参照，覆盖表和稳定标签翻转用于量化这一变化。'
        '各数据集中改善的方向与幅度应按上述固定池的配对结果分别解释。'
        '精确配平、候选竞争及留出目标的评价增加了材料应用证据，并保留了样本内竞争相、'
        '共享相导致的相关性和覆盖缺口。池增量关联不能直接解释为训练相或验证相的独立因果贡献。'
        '逐结构结果不被当作相互独立的观测来推断显著性。','',
        '## 计算资源','',
        f'验证阶段记录 {resources["validation_seconds"]:.1f} 秒。逐 checkpoint 推理累计 '
        f'{resources["inference_seconds"]:.1f} 秒，最高 GPU reserved '
        f'{resources["peak_gpu_reserved_gib"]:.2f} GiB。CPU 凸包阶段记录 '
        f'{resources["solve_seconds"]:.1f} 秒，最高进程 RSS {resources["peak_cpu_mib"]:.1f} MiB。'
        '推理时间属于扩池评价计算成本。','']
    (HERE/'H3_Full_Evaluation_Report_CN.md').write_text('\n'.join(lines))
    latex=[r'% Requires booktabs. MAE and RMSE in meV/atom.']
    for ds in DATASETS:
        latex += [r'\begin{table}[t]',r'\centering',
            r'\caption{'+ds+r': expanded-candidate-pool convex-hull evaluation on held-out test structures. '
            r'Values are mean $\pm$ sample SD across five matched seeds.}',
            r'\begin{tabular}{lrrrr}',r'\toprule',
            r'Method & MAE & RMSE & Stable F1 & Near-hull F1 \\',r'\midrule']
        for name in NAMES:
            latex.append(r'\multicolumn{5}{l}{\textit{'+name+r'}} \\')
            q=summary[(summary.dataset==ds)&(summary.pool==name)&(summary.cohort==base_cohort)]
            for r in q.itertuples():
                cells=[]
                for metric,precision in [('mae_meV_atom',2),('rmse_meV_atom',2),('stable_f1',3),('near_hull_f1',3)]:
                    cells.append('$'+f'{getattr(r,metric+"_mean"):.{precision}f}'+r'\pm'+
                                 f'{getattr(r,metric+"_std"):.{precision}f}'+'$')
                latex.append(' & '.join([r.method]+cells)+r' \\')
        latex += [r'\bottomrule',r'\end{tabular}',r'\end{table}','']
    (HERE/'H3_Paper_Results_EN.tex').write_text('\n'.join(latex))
    import os
    with TemporaryDirectory(dir=HERE) as config:
        os.environ['MPLCONFIGDIR']=config
        figure(summary,paired,cover)


def figure(summary,paired,cover):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'legend.frameon':False})
    palette=['#4B5967','#227892','#A45336','#405F28']
    labels=['Test','+ Train','+ Validation','+ Train and validation']
    methods=h1.SHOW_METHODS
    with PdfPages(HERE/'H3_Paper_Results_EN.pdf') as pdf:
        fig,ax=plt.subplots(2,2,figsize=(9,6),layout='constrained')
        for i,ds in enumerate(DATASETS):
            q=cover[(cover.dataset==ds)&(cover.scope=='multinary')].set_index('pool').loc[list(NAMES)]
            ax[i,0].bar(labels,q.total_pool,color=palette)
            ax[i,1].bar(labels,100*q.endpoint_complete/q.targets,color=palette)
            ax[i,0].set_ylabel(ds+'\nCandidate phases')
            ax[i,1].set_ylabel('Targets with all unary endpoints (%)')
            ax[i,1].set_ylim(0,105)
            for a in ax[i]:
                a.tick_params(axis='x',labelrotation=15)
        fig.suptitle('Frozen-pool coverage on held-out test structures')
        pdf.savefig(fig);plt.close(fig)

        fig,ax=plt.subplots(2,3,figsize=(12,6.6),layout='constrained')
        for i,ds in enumerate(DATASETS):
            for k,(metric,title) in enumerate((('mae_meV_atom','Hull-distance MAE (meV/atom)'),
                    ('stable_f1','Stable-phase F1'),('near_hull_f1','Near-hull F1 (50 meV/atom)'))):
                a=ax[i,k]
                for j,name in enumerate(NAMES):
                    q=summary[(summary.dataset==ds)&(summary.pool==name)&(summary.cohort=='all_test')].set_index('method')
                    q=q.loc[[m for m in methods if m in q.index]]
                    a.errorbar(q[metric+'_mean'],np.arange(len(q))+(j-1.5)*.19,xerr=q[metric+'_std'],
                               fmt=['o','s','^','D'][j],color=palette[j],capsize=2,ms=3,label=labels[j])
                a.set_yticks(range(len(q)),q.index if k==0 else ['']*len(q))
                a.invert_yaxis()
                a.set_xlabel(title)
                a.grid(axis='x',alpha=.25)
                if k==0:a.set_title(ds,loc='left')
        handles,labs=ax[0,0].get_legend_handles_labels()
        fig.legend(handles,labs,loc='outside upper center',ncol=4)
        pdf.savefig(fig);plt.close(fig)

        fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
        for i,ds in enumerate(DATASETS):
            a=ax[i]
            for j,name in enumerate(NAMES):
                q=paired[(paired.dataset==ds)&(paired.pool==name)&(paired.cohort=='all_test')
                         &(paired.metric=='mae_meV_atom')].set_index('comparator')
                q=q.loc[[m for m in methods if m in q.index]]
                y=q.improvement_mean.to_numpy()
                a.errorbar(y,np.arange(len(q))+(j-1.5)*.17,
                    xerr=np.vstack([y-q.ci95_t_lower.to_numpy(),q.ci95_t_upper.to_numpy()-y]),
                    fmt=['o','s','^','D'][j],color=palette[j],capsize=2,ms=3,label=labels[j])
            a.axvline(0,color='#aaaaaa',lw=1)
            a.set_yticks(range(len(q)),q.index)
            a.invert_yaxis()
            a.set_title(ds)
            a.set_xlabel('Comparator minus GC-CNS MAE (meV/atom)')
        handles,labs=ax[0].get_legend_handles_labels()
        fig.legend(handles,labs,loc='outside upper center',ncol=4)
        fig.supxlabel('Descriptive 95% paired-seed Student t intervals on fixed candidate pools')
        pdf.savefig(fig);plt.close(fig)


def analyze():
    receipts=[json.loads((HERE/'hulls'/ds/f'p{i}.json').read_text()) for ds in DATASETS for i in range(4)]
    seed=pd.DataFrame([x for r in receipts for x in r['seed']])
    classes=pd.DataFrame([x for r in receipts for x in r['classes']])
    cover=pd.DataFrame([x for r in receipts for x in r['coverage']])
    cross=pd.DataFrame([x for r in receipts for x in r['cross']])
    assert len(seed)==len(NAMES)*180 and len(classes)==len(NAMES)*360
    assert (cross.unstable_to_stable==0).all() and (cross.far_to_near==0).all()
    sums=[]
    pairs=[]
    for name,b in seed.groupby('pool',sort=False):
        sums.append(h1.summarize(b.drop(columns='pool')).assign(pool=name))
        pairs.append(h1.comparisons(b).assign(pool=name))
    summary=pd.concat(sums,ignore_index=True)
    paired=pd.concat(pairs,ignore_index=True)
    h1metrics=pd.read_csv(HERE.parent/'Phase_H1_Full_Evaluation/H1_Seed_Level_Metrics.csv')
    keys=['dataset','cohort','method','seed']
    compared=seed[seed.pool=='Test'].merge(h1metrics[keys+['mae_meV_atom','rmse_meV_atom']],
                                         on=keys,suffixes=('_h3','_h1'),validate='one_to_one')
    assert len(compared)==180
    for name in ('mae','rmse'):
        delta=abs(compared[f'{name}_meV_atom_h3']-compared[f'{name}_meV_atom_h1'])
        assert delta.max()<.001, ('H1 parity failure',name,delta.max())
    for data,name in [(seed,'Seed_Level_Metrics'),(classes,'Stability_Classification'),
                      (cover,'Coverage_Analysis'),(cross,'H1_Comparison'),
                      (summary,'Summary_Metrics'),(paired,'Paired_Comparisons')]:
        data.to_csv(HERE/f'H3_{name}.csv',index=False)
    path=HERE/'H3_Phase_Level_Results.csv.gz'
    temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wb',compresslevel=3) as out:
        for i,r in enumerate(receipts):
            with gzip.open(r['output'],'rb') as f:
                if i:
                    next(f)
                shutil.copyfileobj(f,out)
    temp.replace(path)
    manifest=pd.DataFrame([json.loads(p.read_text()) for p in
                           sorted((HERE/'H3_Phase_Predictions').glob('*/*.csv.json'))])
    assert len(manifest)==60 and manifest.passed.all()
    manifest.to_csv(HERE/'H3_Inference_Manifest.csv',index=False)
    validation=pd.concat([pd.read_csv(HERE/f'validation_{ds}.csv') for ds in DATASETS],ignore_index=True)
    assert len(validation)==4 and validation.passed.all()
    validation.to_csv(HERE/'H3_Inference_Validation.csv',index=False)
    timing=pd.concat([validation.assign(stage='validation'),manifest.assign(stage='inference'),
        pd.DataFrame([{k:v for k,v in d.items() if k not in ('seed','classes','coverage','cross')}
                      for d in receipts]).assign(stage='convex_hull')],ignore_index=True)
    timing.to_csv(HERE/'H3_Runtime_Memory.csv',index=False)
    resource_summary=dict(validation_seconds=float(validation.seconds.sum()),inference_seconds=float(manifest.seconds.sum()),
        peak_gpu_reserved_gib=float(manifest.peak_reserved_bytes.max()/2**30),
        solve_seconds=sum(x['seconds'] for x in receipts),
        peak_cpu_mib=max(x['peak_cpu_rss_mib'] for x in receipts),phase_rows=sum(x['phase_rows'] for x in receipts))
    publication(summary,paired,cover,cross,resource_summary)
    assert b'/Subtype /Image' not in (HERE/'H3_Paper_Results_EN.pdf').read_bytes()
    save(HERE/'H3_Resources.json',resource_summary)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=(*DATASETS,'analyze'))
    stage=a.parse_args().stage
    if stage=='analyze':
        analyze()
    else:
        numerical(stage)
