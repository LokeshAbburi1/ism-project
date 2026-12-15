import numpy as np
from sklearn.metrics import roc_auc_score,roc_curve
from train import data,split,region,sigl,clsw,MC
from evaluate import allpred
D=data();_,_,te=split(D);D={k:v[te] for k,v in D.items()};k=region(D);D={a:v[k] for a,v in D.items()};o,c=allpred(D)
dm=D['pid']==MC.index('DM_Mv1000');hg=D['pid']==MC.index('ggH_inv');vb=D['pid']==MC.index('VBF_inv');bk=~(dm|hg|vb);w=clsw(D,bk|hg|vb);print('counts',dm.sum(),hg.sum(),vb.sum(),bk.sum())
rng=np.random.default_rng(3)
def st(s,sig):
    z=sig|bk;W=np.where(sig,1,w)[z];y=sig[z];f,t,_=roc_curve(y,s[z],sample_weight=W);e=np.interp(.01,f,t),np.interp(.1,f,t);return roc_auc_score(y,s[z],sample_weight=W),*e
for nm,sig in(('unseen DM',dm),('ggH (trained)',hg),('VBF (trained)',vb)):
    print(nm,'[AUC, signal kept at 1% bkg, at 10% bkg]')
    for m,L in o.items():print('  MET cut ',m,np.round(np.mean([st(np.hypot(*p.T),sig) for p in L],0),4),'sd',np.round(np.std([st(np.hypot(*p.T),sig) for p in L],0),4))
    for m,L in c.items():print('  score   ',m,np.round(np.mean([st(s,sig) for s in L],0),4))
a=np.hypot(*o['PF MET'][0].T);b=[np.hypot(*p.T) for p in o['Sloped trees (ours)']];z=np.where(dm|bk)[0];d=[]
for _ in range(200):
    i=rng.choice(z,len(z));f=lambda s:np.array([roc_auc_score(dm[i],s[i],sample_weight=np.where(dm[i],1,w[i])),np.interp(.01,*roc_curve(dm[i],s[i],sample_weight=np.where(dm[i],1,w[i]))[:2])]);d.append(np.mean([f(x) for x in b],0)-f(a))
print('ours - PF, unseen DM [AUC, eff at 1%]: mean',np.mean(d,0),'95%',np.percentile(d,[2.5,97.5],0))
