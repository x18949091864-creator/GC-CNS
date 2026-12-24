"""Post hoc composition novelty and duplicate sensitivity; frozen best predictions only."""
import sys, zipfile, io, math, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as student_t
P=Path(__file__).resolve().parents[1]; D=P/'plot_data'
DATA=Path(sys.argv[1]).resolve()
def read(p): return pd.read_csv(DATA/p,compression='gzip' if p.endswith('.gz') else None)
def npz(p): return np.load(DATA/p,allow_pickle=False)
symbols='H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split()
Z={s:i+1 for i,s in enumerate(symbols)}
def reduce(tokens):
    g=math.gcd(*[v for k,v in tokens]); return tuple(sorted((k,v//g) for k,v in tokens))
def formula(s):
    x=[q.split(':') for q in re.split('[,|]',s)]
    return reduce([(int(k) if k.isdigit() else Z[k],int(v)) for k,v in x])
def count_form(a):
    return [reduce([(int(i)+1,int(row[i])) for i in np.flatnonzero(row)]) for row in a]
def chem(f):return tuple(k for k,v in f)
idx=read('02_original_prediction/Prediction_Index.csv')
metrics=pd.read_csv(D/'formation_and_contrasts_seeds.csv').query("checkpoint=='best'")
per=[];summ=[];compar=[];members=[]
for ds in ['JARVIS-DFT','MP2018']:
    inputs={}
    for _,r in idx.query("dataset==@ds and architecture=='AtomNet'").iterrows(): inputs.setdefault(r.method,[]).append((r.seed,r.path))
    inputs['DBCS']=[(s,f'04_supplement/H6/{ds}/predictions/{s}/Test_best.csv.gz') for s in range(204,209)]
    if ds=='MP2018': inputs['RMS-CNS']=[(s,f'04_supplement/H5/{ds}/predictions/{s}/Test_best.csv.gz') for s in range(204,209)]
    ref=None; E={}
    for m,items in sorted(inputs.items()):
        ee=[]
        for seed,p in sorted(items):
            a=read(p).sort_values('raw_index').reset_index(drop=True); assert a.raw_index.is_unique
            f=a.composition.map(formula)
            if 'dft_eV_atom' in a: y=a.dft_eV_atom; e=(a.prediction_eV_atom-y).abs()
            else: y=a.y_true if 'y_true' in a else (a.true_formation_energy if 'true_formation_energy' in a else a.target); e=a.absolute_error
            x=pd.DataFrame({'raw_index':a.raw_index,'formula':f,'y':y})
            if ref is None: ref=x
            else: assert ref.raw_index.equals(x.raw_index) and ref.formula.equals(x.formula) and np.allclose(ref.y,x.y,atol=1e-6,rtol=0),(ds,m,seed)
            val=metrics.query('dataset==@ds and method==@m and seed==@seed').formation_mae
            assert len(val)==1 and abs(e.mean()-val.iloc[0])<1e-7,(ds,m,seed,e.mean(),val)
            ee.append(e.to_numpy()*1000)
        assert [s for s,p in sorted(items)]==list(range(204,209))
        E[m]=np.stack(ee)
    f=list(ref.formula); names=list(E)
    if ds=='JARVIS-DFT':
        a=npz('01_protocol/atomnet_jarvis/results/official_train_composition.npz')
        ident=read('01_protocol/atomnet_jarvis/results/cns7/CNS7_EVALUATION_IDENTITIES.csv')
        train=count_form(a['counts']); val=list(ident.query("split=='val'").bootstrap_group.map(formula))
        ti=ident.query("split=='test'").set_index('raw_index').loc[ref.raw_index]
        assert list(ti.bootstrap_group.map(formula))==f
        masks={'dedup_A':ti.confirmed_only_keep.to_numpy().astype(bool),'dedup_B':ti.sensitivity_keep.to_numpy().astype(bool)}
    else:
        a=npz('01_protocol/atomnet_mp/CNS10A_COMPOSITION.npz')
        train=count_form(a['train_counts']); val=count_form(a['validation_counts'])
        mp=dict(zip(a['test_raw_index'],count_form(a['test_counts'])))
        assert [mp[i] for i in ref.raw_index]==f
        masks={}
    # verify archived training & validation composition identity against pool wherever available
    pool=read(f'03_hull/H3/pool_{ds}.csv.gz')
    assert set(pool.query("split!='test'").composition.map(formula)) <= set(train+val)
    fs=set(train+val); cs={chem(k) for k in fs}; uf=np.array([k not in fs for k in f]); uc=np.array([chem(k) not in cs for k in f])
    assert not np.any(uc & ~uf)
    masks.update({'official':np.ones(len(f),bool),'unseen_formula':uf,'seen_formula':~uf,'unseen_system':uc,'seen_system':~uc,'hull_targets':ref.raw_index.isin(pool.query("split=='test'").raw_index).to_numpy()})
    for i,k in enumerate(f): members.append((ds,ref.raw_index[i],str(k),str(chem(k)),int(uf[i]),int(uc[i])))
    for group,mask in masks.items():
        n=int(mask.sum()); ff=np.array([str(k) for k in f])[mask]; labels,gi=np.unique(ff,return_inverse=True); g=len(labels)
        seedmeans={m:E[m][:,mask].mean(1) for m in names}
        for m,v in seedmeans.items():
            per.extend((ds,group,m,s,j) for s,j in zip(range(204,209),v))
            summ.append((ds,group,m,n,g,v.mean(),v.std(ddof=1)))
        sums=np.stack([np.bincount(gi,weights=E[m][:,mask].mean(0),minlength=g) for m in names],axis=1)
        rng=np.random.default_rng(20261126); draws=np.stack([sums[rng.integers(0,g,g)].sum(0) for _ in range(2000)])
        for m in ['GC-CNS','RMS-CNS','DBCS']:
            for b in ['Base','Random','Shuffled']:
                delta=seedmeans[b]-seedmeans[m]; mean=delta.mean(); half=student_t.ppf(.975,4)*delta.std(ddof=1)/np.sqrt(5); j,k=names.index(m),names.index(b)
                lo,hi=np.percentile(100*(draws[:,k]-draws[:,j])/draws[:,k],[2.5,97.5])
                compar.append((ds,group,m,b,n,g,mean,100*mean/seedmeans[b].mean(),mean-half,mean+half,lo,hi))
        print(ds,group,n,g, 'Base',seedmeans['Base'].mean(),'GC',seedmeans['GC-CNS'].mean())
for data,cols,name in [(per,'dataset group method seed mae_mev','subgroup_seed_metrics'),(summ,'dataset group method structures formula_clusters mae_mev sd_mev','subgroup_summary'),(compar,'dataset group candidate control structures formula_clusters gain_mev gain_pct seed_t_low_mev seed_t_high_mev bootstrap_low_pct bootstrap_high_pct','subgroup_comparisons'),(members,'dataset raw_index reduced_formula exact_element_set unseen_formula unseen_system','subgroup_membership')]:
    pd.DataFrame(data,columns=cols.split()).to_csv(D/(name+'.csv'),index=False)
