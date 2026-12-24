"""Regenerate the paired-seed expanded-pool hull MAE interval table."""
from pathlib import Path
import pandas as pd
from scipy.stats import t
P=Path(__file__).resolve().parents[1]
x=pd.read_csv(P/'plot_data/full_pool_hull_seeds.csv')
old=pd.read_csv(P/'plot_data/hull_paired.csv')
pairs=[('GC-CNS','Base'),('RMS-CNS','Base'),('DBCS','Base'),('Fixed CNS','Base'),('Random','Base'),('Shuffled','Base'),('AtomRef','Base'),('GC-CNS','Fixed CNS'),('GC-CNS','Random'),('GC-CNS','Shuffled'),('GC-CNS','DBCS'),('RMS-CNS','GC-CNS'),('RMS-CNS','DBCS')]
rows=[]
for a,b in pairs:
 row=[a+' vs '+b]
 for ds in ['JARVIS-DFT','MP2018']:
  p=x[x.dataset==ds].pivot(index='seed',columns='method',values='mae_meV_atom')
  if not {a,b}<=set(p.columns): row.append('--'); continue
  d=p[b]-p[a]; assert d.size==5
  gain=d.mean(); low,high=t.interval(.95,len(d)-1,loc=gain,scale=d.std(ddof=1)/len(d)**.5)
  q=old.query("dataset==@ds and metric=='mae_meV_atom' and candidate==@a and comparison==@b")
  if len(q): assert abs(q.iloc[0].gain-gain)<1e-8 and abs(q.iloc[0].low-low)<1e-8 and abs(q.iloc[0].high-high)<1e-8
  row.append(f'{gain:.3f} [{low:.3f}, {high:.3f}]')
 rows.append(' & '.join(row)+r' \\')
(P/'tables/hull_intervals.tex').write_text(r'\begin{tabular}{lrr}\toprule'+'\n'+r'Comparison & JARVIS-DFT & MP2018\\\midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}'+'\n')
