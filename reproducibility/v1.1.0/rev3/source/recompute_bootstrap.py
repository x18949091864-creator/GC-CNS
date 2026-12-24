"""Conditional paired reduced-formula cluster bootstrap from saved best predictions.
No fitting, inference or hull solve. Run: python source/recompute_bootstrap.py path/to/GC-CNS_JCIM_Paper_Data.zip
"""
import sys, zipfile, math, re
from pathlib import Path
import numpy as np, pandas as pd
root=Path(__file__).resolve().parents[1]; D=root/'plot_data'
DATA=Path(sys.argv[1]).resolve()
def read(p): return pd.read_csv(DATA/p,compression='gzip' if p.endswith('.gz') else None)
idx=read('02_original_prediction/Prediction_Index.csv')
def reduced(s):
    tokens=[x.split(':') for x in re.split('[,|]',s)]
    g=math.gcd(*[int(q[1]) for q in tokens])
    return '|'.join(f'{k}:{int(v)//g}' for k,v in sorted(tokens))
out=[]; metrics=pd.read_csv(D/'formation_and_contrasts_seeds.csv').query("checkpoint=='best'")
for ds,backbone in [('JARVIS-DFT','AtomNet'),('MP2018','AtomNet'),('JARVIS-DFT','ALIGNN')]:
    rows=idx.query('dataset==@ds and architecture==@backbone')
    inputs={}
    for _,r in rows.iterrows(): inputs.setdefault(r.method,[]).append((r.seed,r.path))
    if backbone=='AtomNet':
        inputs['DBCS']=[(s,f'04_supplement/H6/{ds}/predictions/{s}/Test_best.csv.gz') for s in range(204,209)]
        if ds=='MP2018': inputs['RMS-CNS']=[(s,f'04_supplement/H5/{ds}/predictions/{s}/Test_best.csv.gz') for s in range(204,209)]
    # identity/composition alignment across every seed and method, independent of row ordering.
    ref=None; E={}
    for method,items in sorted(inputs.items()):
        ee=[]
        for seed,p in sorted(items):
            t=read(p).sort_values('raw_index').reset_index(drop=True); assert t.raw_index.is_unique
            if 'dft_eV_atom' in t:
                y=t.dft_eV_atom; e=(t.prediction_eV_atom-y).abs()
            elif 'y_true' in t: y=t.y_true; e=t.absolute_error
            elif "true_formation_energy" in t: y=t.true_formation_energy; e=t.absolute_error
            else: y=t.target; e=t.absolute_error
            x=t[['raw_index','composition']].copy(); x['formula']=x.composition.map(reduced); x['y']=y
            if ref is None: ref=x
            else:
                assert np.array_equal(ref.raw_index,x.raw_index) and np.array_equal(ref.formula,x.formula),(ds,method,seed)
                assert np.allclose(ref.y,x.y,atol=1e-6,rtol=0)
            if backbone=='AtomNet':
                v=metrics.query('dataset==@ds and method==@method and seed==@seed').formation_mae
                assert len(v)==1 and abs(e.mean()-v.iloc[0])<1e-7,(ds,method,seed,e.mean(),v)
            ee.append(np.asarray(e))
        E[method]=np.mean(ee,axis=0)
    names=list(E); g=pd.DataFrame(E); g['formula']=ref.formula
    group=g.groupby('formula',sort=True); sums=group[names].sum().values
    n=len(sums); rng=np.random.Generator(np.random.PCG64(20261126))
    draws=np.empty((2000,len(names)))
    for i in range(2000): draws[i]=sums[rng.integers(0,n,n)].sum(axis=0)
    # structure-weighted relative MAE reduction; shared cluster resamples.
    pairs=[(a,'Base') for a in ['GC-CNS','RMS-CNS','DBCS'] if a in E]+[(a,b) for a in ['GC-CNS','RMS-CNS','DBCS'] if a in E for b in ['Random','Shuffled'] if b in E]+[(a,b) for a,b in [('GC-CNS','AtomRef'),('GC-CNS','RMS-CNS'),('GC-CNS','DBCS'),('RMS-CNS','DBCS')] if a in E and b in E]
    for a,b in pairs:
        ac,bc=names.index(a),names.index(b)
        delta=100*(E[b].mean()-E[a].mean())/E[b].mean()
        boot=100*(draws[:,bc]-draws[:,ac])/draws[:,bc]
        lo,hi=np.percentile(boot,[2.5,97.5])
        out.append([ds,backbone,a,b,delta,lo,hi,len(ref),n,2000,20261126])
    print(ds,backbone,len(ref),n,'methods',names)
o=pd.DataFrame(out,columns=['dataset','backbone','candidate','control','relative_gain_pct','low_pct','high_pct','structures','formula_clusters','resamples','rng_seed'])
o.to_csv(D/'formula_cluster_bootstrap.csv',index=False)
print(o.to_string(index=False))
