import numpy as np
from evaluate import allpred
D=dict(np.load('data/p_Mu_2016H.npz'));k=np.hypot(*D['tru'].T)>100;D={a:v[k] for a,v in D.items()};p,_=allpred(D)
np.savez('results/real_errors.npz',**{m:np.mean([np.hypot(*(a-D['tru']).T) for a in q],0) if len(q)==1 else np.stack([np.hypot(*(a-D['tru']).T) for a in q]) for m,q in p.items()})
for m,q in p.items():print(m,np.mean([np.sqrt((np.hypot(*(a-D['tru']).T)**2).mean()) for a in q]))
