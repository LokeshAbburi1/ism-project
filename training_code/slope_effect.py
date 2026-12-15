import numpy as np
from evaluate import allpred,resol
from train import data,split,MC,sigl
rng=np.random.default_rng(11);O='Sloped trees (ours)';C=['Frozen trees + CNN+GNN','CNN+GNN','BDT']
def metrics(p,t):
    e=np.hypot(*(p-t).T);r=resol(p,t);return np.array([np.sqrt((e**2).mean()),np.median(e),r['par'],r['perp'],100*(e>80).mean()])
N=['RMS error','median error','width along','width across','errors >80 GeV']
def run(nm,o,t,B):
    print(nm,len(t))
    for c in C:
        d=[]
        for _ in range(B):
            i=rng.integers(0,len(t),len(t));a=np.mean([metrics(o[O][s][i],t[i]) for s in rng.integers(0,3,3)],0);k=len(o[c]);b=np.mean([metrics(o[c][s][i],t[i]) for s in rng.integers(0,k,k)],0);d.append(100*(1-a/b))
        d=np.array(d);f=lambda m:np.mean([metrics(p,t) for p in o[m]],0);pt=100*(1-f(O)/f(c))
        for j,n in enumerate(N):print(f'   vs {c:24s}{n:16s}{pt[j]:+6.2f}%  95% {np.percentile(d[:,j],2.5):+.2f} to {np.percentile(d[:,j],97.5):+.2f}')
for n in('Mu_2016G','Mu_2016H'):
    D=dict(np.load(f'data/p_{n}.npz'));k=np.hypot(*D['tru'].T)>100;D={a:v[k] for a,v in D.items()};o,_=allpred(D);run(n,o,D['tru'],400)
D=data();_,_,te=split(D);te&=D['pid']!=MC.index('DM_Mv1000');D={k:v[te] for k,v in D.items()};o,_=allpred(D);run('simulation',o,D['tru'],100)
