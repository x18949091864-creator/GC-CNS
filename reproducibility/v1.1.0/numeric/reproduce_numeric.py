"""Check released numerical results using only the unpacked release data."""
import argparse
from collections import defaultdict
from fractions import Fraction
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import t

DS=('JARVIS-DFT','MP2018')
FULL='Test + Train + Validation'
STABLE=1e-6
NEAR=.05
SEEDS=set(range(204,209))


def score(err):
    return float(np.abs(err).mean()),float(np.sqrt((err**2).mean()))


def checks(root,out):
    records=[]
    def check(case,value,expected,tol=1e-9):
        records.append(dict(case=case,computed=value,archived=expected,tolerance=tol,
                            status='PASS' if abs(value-expected)<=tol else 'MISMATCH'))
    rev=root/'rev3/plot_data'
    revpoint=pd.read_csv(rev/'formation_and_contrasts_seeds.csv').query('checkpoint=="best"')
    ppm={}
    for ds in DS:
        pds=revpoint[revpoint.dataset==ds]
        for (m,s),x in pds.groupby(['method','seed']):
            assert len(x)==1
        idx=pd.read_csv(root/'02_original_prediction/Prediction_Index.csv')
        idx=idx[(idx.dataset==ds)&idx.architecture.eq('AtomNet')]
        paths=[(r.method,int(r.seed),root/r.path) for r in idx.itertuples()]
        paths += [(m,s,root/f'04_supplement/{ph}/{ds}/predictions/{s}/Test_best.csv.gz')
                  for m,ph in [('DBCS','H6')]+([('RMS-CNS','H5')] if ds=='MP2018' else []) for s in sorted(SEEDS)]
        design=pd.read_csv(root/f'04_supplement/H6/{ds}/Frozen_Balanced_Design.csv.gz')
        frozen=None
        values=[]
        for method,seed,path in paths:
            p=pd.read_csv(path,float_precision='round_trip').sort_values('raw_index')
            assert p.raw_index.is_unique
            ic=next(c for c in ['stable_sample_id','sample_id'] if c in p)
            assert p[ic].is_unique
            if 'dft_eV_atom' in p: label,pred=p.dft_eV_atom.to_numpy(),p.prediction_eV_atom.to_numpy()
            elif 'y_true' in p: label,pred=p.y_true.to_numpy(),p.y_pred.to_numpy()
            elif 'true_formation_energy' in p: label,pred=p.true_formation_energy.to_numpy(),p.predicted_formation_energy.to_numpy()
            else: label,pred=p.target.to_numpy(),p.prediction.to_numpy()
            native=label.astype(np.float32).astype(np.float64)
            # Rev3 point tables use native MP FP32 labels. JARVIS source targets are already native.
            y=native if ds=='MP2018' else label
            if frozen is None:
                gids=p[ic].tolist()
                order=dict(zip(p.raw_index,range(len(p))))
                group=defaultdict(list)
                for i,c in enumerate(p.composition): group[c].append(i)
                pairs=[q for g in group.values() for q in itertools.combinations(g,2)]
                a,b=np.asarray(pairs).T
                truth=y[a]-y[b]
                valid=np.abs(truth)>1e-8
                indices=[];weights=[];ptr=[0]
                for r in design.itertuples():
                    indices += [order[int(r.target_raw_index)],*[order[int(i)] for i in str(r.competitors).split('|')]]
                    weights += [1.,*[float(Fraction(i)) for i in str(r.coefficients).split('|')]]
                    ptr.append(len(indices))
                W=csr_matrix((weights,indices,ptr),shape=(len(design),len(p)))
                frozen=y.copy()
            else:
                assert p[ic].tolist()==gids and np.allclose(frozen,y,atol=1e-7,rtol=0)
            mae,rmse=score(pred-y)
            delta=pred[a]-pred[b]
            rmae,rrmse=score(delta-truth)
            bmae,brmse=score(W@pred-design.dft_difference_eV_atom.to_numpy())
            rank=np.mean(((np.abs(delta)>1e-8)&(np.sign(delta)==np.sign(truth)))[valid])
            ref=pds.query('method==@method and seed==@seed').iloc[0]
            for name,value in [('formation_mae',mae),('formation_rmse',rmse),('relative_mae',rmae),
                    ('relative_rmse',rrmse),('ranking_accuracy',rank),('fixed_balance_mae',bmae),('fixed_balance_rmse',brmse)]:
                check(f'{ds}/{method}/{seed}/{name}',value,ref[name],1e-7 if name!='ranking_accuracy' else 1e-12)
            values.append(dict(method=method,seed=seed,value=mae))
        ppm[ds]=pd.DataFrame(values)
    h3=root/'03_hull/H3'
    dft=[]
    for ds in DS:
        pool=pd.read_csv(h3/f'pool_{ds}.csv.gz')
        count=(54288,5379) if ds==DS[0] else (69153,6908)
        assert len(pool)==count[0] and pool.split.eq('test').sum()==count[1]
        assert pool.raw_index.is_unique and pool.stable_sample_id.is_unique
        for i in range(4):
            x=pd.read_csv(h3/f'DFT_reference/{ds}/p{i}.csv.gz')
            assert len(x)==count[1] and x.raw_index.is_unique
            x['dataset']=ds
            dft.append(x[['pool','dataset','raw_index','above_hull_eV_atom']])
    y=pd.concat(dft,ignore_index=True).rename(columns={'above_hull_eV_atom':'ref'})
    assert not y.duplicated(['pool','dataset','raw_index']).any()
    h3seed=pd.read_csv(h3/'H3_Seed_Level_Metrics.csv')
    pieces=[]
    # Merge in chunks to limit memory use, then keep only the numeric evaluation fields.
    for x in pd.read_csv(h3/'H3_Phase_Level_Results.csv.gz',chunksize=80000,usecols=[
        'dataset','pool','raw_index','method','seed','arity','endpoint_complete','exclude_self_feasible','above_hull_eV_atom']):
        q=x[x.method!='DFT'].merge(y,on=['pool','dataset','raw_index'],how='left',validate='many_to_one')
        assert q.ref.notna().all()
        pieces.append(q)
    everything=pd.concat(pieces,ignore_index=True)
    del pieces
    assert not everything.duplicated(['dataset','pool','method','seed','raw_index']).any()
    hull=[]
    def hscore(x,ref):
        mae,rmse=score(1000*(x-ref))
        values={'mae_meV_atom':mae,'rmse_meV_atom':rmse}
        for key,threshold in [('stable',STABLE),('near_hull',NEAR)]:
            a=x<=threshold;b=ref<=threshold
            tp=int((a&b).sum()); fp=int((a&~b).sum());fn=int((~a&b).sum());tn=int((~a&~b).sum())
            values.update({f'{key}_{k}':v for k,v in dict(tp=tp,fp=fp,fn=fn,tn=tn,
                        precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn)).items()})
        return values
    for key,g in everything.groupby(['dataset','pool','method','seed'],sort=False):
        ds,pool,method,seed=key
        assert len(g)==(5379 if ds==DS[0] else 6908)
        for cohort,mask in [('all_test',np.ones(len(g),bool)),
            ('endpoint_complete_multinary',g.endpoint_complete & g.arity.gt(1)),
            ('exclude_self_feasible',g.exclude_self_feasible)]:
            sub=g.loc[mask]
            v=hscore(sub.above_hull_eV_atom.to_numpy(),sub.ref.to_numpy())
            inp=h3seed.query('dataset==@ds and pool==@pool and method==@method and seed==@seed and cohort==@cohort')
            assert len(inp)==1
            for name,value in v.items():
                check(f'H3/{ds}/{pool}/{method}/{int(seed)}/{cohort}/{name}',value,inp.iloc[0][name],1e-8)
            if pool==FULL and cohort=='all_test':
                hull.append(dict(dataset=ds,method=method,seed=int(seed),**v))
    for phase,ds in [('H5','MP2018'),('H6','JARVIS-DFT'),('H6','MP2018')]:
        base=root/f'04_supplement/{phase}/{ds}'
        p=pd.read_csv(base/'Expanded_Hull_Phase_Level.csv.gz')
        ref=pd.read_csv(h3/f'DFT_reference/{ds}/p3.csv.gz').set_index('raw_index')
        saved=pd.read_csv(base/'Expanded_Hull_Seed_Metrics.csv').query('cohort=="all_test"')
        for seed,x in p.groupby('seed'):
            assert x.raw_index.is_unique and set(x.raw_index)==set(ref.index)
            y0=ref.loc[x.raw_index].above_hull_eV_atom.to_numpy()
            assert np.allclose(x.dft_above_hull_eV_atom,y0,rtol=0,atol=1e-12)
            method=x.method.iloc[0]
            v=hscore(x.model_above_hull_eV_atom.to_numpy(),y0)
            for name,value in v.items():
                check(f'{phase}/{ds}/{seed}/hull/{name}',value,saved.query('seed==@seed').iloc[0][name],1e-8)
            hull.append(dict(dataset=ds,method=method,seed=int(seed),**v))
    hf=pd.DataFrame(hull)
    rv=pd.read_csv(rev/'full_pool_hull_seeds.csv')
    for r in hf.itertuples():
        q=rv[(rv.dataset==r.dataset)&rv.method.eq(r.method)&rv.seed.eq(r.seed)]
        assert len(q)==1
        for field in ['mae_meV_atom','rmse_meV_atom','stable_f1','near_hull_f1']:
            check(f'Rev3/{r.dataset}/{r.method}/{r.seed}/{field}',getattr(r,field),q.iloc[0][field],1e-8)
    for file,scope in [('hull_paired.csv','hull'),('formation_paired.csv','point')]:
        ref=pd.read_csv(rev/file)
        for r in ref.itertuples():
            if r.metric not in ('mae_meV_atom','formation_mae'):continue
            if scope=='hull':
                q=hf[hf.dataset==r.dataset].pivot(index='seed',columns='method',values='mae_meV_atom')
                d=q[r.comparison]-q[r.candidate]
            else:
                q=ppm[r.dataset].pivot(index='seed',columns='method',values='value')
                d=1000*(q[r.comparison]-q[r.candidate])
            assert set(d.index)==SEEDS
            a=d.mean()
            hw=t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5)
            for k,v in [('gain',a),('low',a-hw),('high',a+hw)]:
                check(f'Rev3/{scope}/{r.dataset}/{r.candidate}-vs-{r.comparison}/{k}',v,getattr(r,k),1e-4)
    pd.DataFrame(records).to_csv(out,index=False)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data_root',type=Path)
    p.add_argument('--output',type=Path,default=Path('Reproduction_Results.csv'))
    args=p.parse_args()
    r=checks(args.data_root,args.output)
    bad=[x for x in r if x['status']!='PASS']
    print(f'{len(r)} purely numerical checks; {len(bad)} differences beyond the frozen comparison tolerances')
    if bad: print(bad[:15])
