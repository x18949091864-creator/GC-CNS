"""Portable HiGHS hull replay for a frozen pool and saved energies."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

SPLITS={'p0':{'test'},'p1':{'test','train'},'p2':{'test','validation'},'p3':{'test','train','validation'}}


def comp(s):
    return {e:int(n) for e,n in (x.split(':') for x in s.split('|'))}


def solve(root,dataset,pool,ids=None,prediction=None):
    df=pd.read_csv(root/f'03_hull/H3/pool_{dataset}.csv.gz',float_precision='round_trip').set_index('raw_index')
    target=df[df.split.eq('test')]
    lookup={i:comp(s) for i,s in df.composition.items()}
    values=df.dft_eV_atom
    if prediction is not None:
        pred=pd.read_csv(prediction,float_precision='round_trip').set_index('raw_index',verify_integrity=True)
        assert pred.stable_sample_id.equals(df.stable_sample_id)
        values=pred.prediction_eV_atom
    selected=target.index if not ids else ids
    assert set(selected)<=set(target.index)
    groups={}
    from collections import defaultdict
    import itertools
    by=defaultdict(list)
    for i in df[df.split.isin(SPLITS[pool])].index:
        by[tuple(sorted(lookup[i]))].append(i)
    rows=[]
    for i in selected:
        s=tuple(sorted(lookup[i]))
        if s not in groups:
            indices=sorted(j for k in range(1,len(s)+1) for sub in itertools.combinations(s,k) for j in by[sub])
            A=np.vstack([np.ones(len(indices)),np.array([
                [lookup[j].get(e,0)/sum(lookup[j].values()) for j in indices] for e in s])])
            groups[s]=(indices,A)
        indices,A=groups[s]
        b=A[:,indices.index(i)]
        p=linprog(values.loc[indices].to_numpy(),A_eq=A,b_eq=b,bounds=(0,None),method='highs',
                  options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert p.success and np.max(np.abs(A@p.x-b))<=2e-9
        delta=values.loc[i]-p.fun
        assert delta>=-2e-9
        rows.append(dict(raw_index=i,hull_eV_atom=p.fun,above_hull_eV_atom=max(0.,delta),candidates=len(indices)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data_root',type=Path)
    p.add_argument('dataset',choices=['JARVIS-DFT','MP2018'])
    p.add_argument('pool',choices=SPLITS)
    p.add_argument('--target',type=int,action='append')
    p.add_argument('--prediction',type=Path)
    args=p.parse_args()
    print(solve(args.data_root,args.dataset,args.pool,args.target,args.prediction).to_csv(index=False))
