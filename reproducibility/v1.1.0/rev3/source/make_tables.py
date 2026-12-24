from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1]
D=P/'plot_data'; T=P/'tables'
T.mkdir(exist_ok=True)
p=pd.read_csv(D/'formation_and_contrasts_seeds.csv'); h=pd.read_csv(D/'full_pool_hull_seeds.csv'); a=pd.read_csv(D/'alignn_per_seed.csv')
order=['Base','Fixed CNS','Random','Shuffled','AtomRef','GC-CNS','RMS-CNS','DBCS']
dslist=['JARVIS-DFT','MP2018']
def write(name,cols,headers,rows):
    (T/name).write_text('\\begin{tabular}{'+cols+'}\\toprule\n'+' & '.join(headers)+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(row)+' \\\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n')
r=[]
for ds in dslist:
    r.append([r'\multicolumn{5}{l}{\textbf{'+ds+'}}'])
    for m in order:
        z=p[(p.dataset==ds)&(p.method==m)]
        if z.empty:continue
        x=z.formation_mae*1000
        r.append([m,f'{x.mean():.3f} $\\pm$ {x.std():.3f}',*[f'{z[k].mean()*1000:.3f}' for k in ['formation_rmse','relative_mae','fixed_balance_mae']]])
write('point.tex','lrrrr',['Method','Formation MAE','Formation RMSE','Same comp. MAE','Balanced MAE'],r)
r=[]
for ds in dslist:
    r.append([r'\multicolumn{5}{l}{\textbf{'+ds+'}}'])
    for m in order:
        z=h[(h.dataset==ds)&(h.method==m)]
        if z.empty:continue
        r.append([m,f'{z.mae_meV_atom.mean():.3f}',f'{z.rmse_meV_atom.mean():.3f}',f'{z.stable_f1.mean():.4f}',f'{z.near_hull_f1.mean():.4f}'])
write('hull.tex','lrrrr',['Method','Hull MAE','Hull RMSE','Stable F1','Near-hull F1'],r)
r=[]
for ds in dslist:
    r.append([r'\multicolumn{5}{l}{\textbf{'+ds+'}}'])
    for m in order:
        z=p[(p.dataset==ds)&(p.method==m)]
        if z.empty:continue
        r.append([m,*[f'{z[k].mean()*s:.3f} $\\pm$ {z[k].std()*s:.3f}' for k,s in [('relative_mae',1000),('relative_rmse',1000),('fixed_balance_rmse',1000)]],f'{z.ranking_accuracy.mean():.4f}'])
write('contrasts.tex','lrrrr',['Method','Same comp. MAE','Same comp. RMSE','Balanced RMSE','Ranking acc.'],r)
r=[]
for ds in dslist:
    r.append([r'\multicolumn{7}{l}{\textbf{'+ds+'}}'])
    for m in order:
        z=p[(p.dataset==ds)&(p.method==m)].sort_values('seed')
        if z.empty:continue
        vals=z.formation_mae*1000
        r.append([m,*[f'{v:.3f}' for v in vals],f'{vals.mean():.3f}'])
write('seeds.tex','lrrrrrr',['Method','204','205','206','207','208','Mean'],r)
r=[]
q=pd.read_csv(D/'formation_paired.csv')
for ds in dslist:
    r.append([r'\multicolumn{5}{l}{\textbf{'+ds+'}}'])
    for cand in ['GC-CNS','RMS-CNS','DBCS']:
        for ctrl in ['Base','Random','Shuffled','DBCS']:
            z=q[(q.dataset==ds)&(q.metric=='formation_mae')&(q.candidate==cand)&(q.comparison==ctrl)]
            if z.empty or ctrl==cand:continue
            z=z.iloc[0];r.append([cand,ctrl,f'{z.gain:+.3f}',f'[{z.low:+.3f}, {z.high:+.3f}]',f'{int(z.wins)}/5'])
write('paired.tex','llrrr',['Candidate','Control','Gain','95\\% interval','Wins'],r)
r=[]
cov=pd.read_csv(D/'pool_coverage.csv')
for ds in dslist:
    r.append([r'\multicolumn{6}{l}{\textbf{'+ds+'}}'])
    for key,name in [('Test','T'),('Test + Train','T+R'),('Test + Validation','T+V'),('Test + Train + Validation','T+R+V')]:
        z=cov[(cov.dataset==ds)&(cov.pool==key)&(cov.scope=='all')].iloc[0]
        w=cov[(cov.dataset==ds)&(cov.pool==key)&(cov.scope=='multinary')].iloc[0]
        r.append([name,f'{z.total_pool:,}',f'{w.endpoint_complete:,}/{w.targets:,}',f'{z.exclude_self_feasible:,}',f'{z.self_only:,}',f'{z.dft_stable:,}'])
write('coverage.tex','lrrrrr',['Pool','Candidates','Multinary endpoints','Exclude self','Self only','DFT stable'],r)
r=[]
for arm,name in [('A0','Base'),('A1','GC-CNS'),('A2','Random'),('A3','Shuffled')]:
    z=a[(a.view=='official')&(a.checkpoint_type=='best')&(a.arm==arm)]
    r.append([name,*[f'{v:.3f}' for v in z.sort_values('seed').mae*1000],f'{z.mae.mean()*1000:.3f} $\\pm$ {z.mae.std()*1000:.3f}',f'{z.rmse.mean()*1000:.3f}'])
write('alignn.tex','lrrrrr',['Method','204','205','206','MAE mean/SD','RMSE'],r)
