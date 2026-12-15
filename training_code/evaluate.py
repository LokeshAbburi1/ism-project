import json,pickle,glob,numpy as np,torch,csv
from sklearn.metrics import roc_auc_score,roc_curve
from train import data,split,region,sigl,clsw,MC,SC,SIG,dev
from model import Net
rng=np.random.default_rng(7)
mean,std=pickle.load(open('results/norm.pkl','rb'));gbs,gbc,gbt=pickle.load(open('results/gb.pkl','rb'))
def nets(mode):return sorted(glob.glob(f'results/{mode}_[0-9].pt'))
def predict(path,D):
    m=path.split('/')[-1].split('_')[0];n=Net(m,D['x'].shape[1],None if m=='nn' else gbt,mean,std);n.load_state_dict(torch.load(path,map_location='cpu'));n.to(dev).eval();P,C=[],[]
    with torch.no_grad():
        for k in range(0,len(D['x']),8192):
            s=slice(k,k+8192);p,c=n(torch.tensor((D['x'][s]-mean)/std).float().to(dev),torch.tensor(D['obj'][s]).float().to(dev),torch.tensor(D['raw'][s]).float().to(dev));P.append(p.cpu().numpy());C.append(c.cpu().numpy())
    return D['met'][:,0]+np.concatenate(P)*SC,np.concatenate(C)
def allpred(D):
    o={'PF MET':[D['met'][:,0]],'PUPPI MET':[D['met'][:,2]],'BDT':[D['met'][:,0]+np.stack([g.predict(D['x']) for g in gbs],1)*SC]};c={'BDT':[gbc.decision_function(D['x'])]}
    for m,l in(('nn','CNN+GNN'),('stacked','Frozen trees + CNN+GNN'),('joint','Sloped trees (ours)')):
        r=[predict(p,D) for p in nets(m)];o[l]=[q[0] for q in r];c[l]=[q[1] for q in r]
    return o,c
q68=lambda a:(np.percentile(a,84)-np.percentile(a,16))/2
def resol(p,t):
    T=np.hypot(*t.T);u=t/np.maximum(T,1e-3)[:,None];par=(p*u).sum(1);per=p[:,1]*u[:,0]-p[:,0]*u[:,1];r=np.mean(par)/np.mean(T);return dict(par=q68(par-T*r)/r,perp=q68(per)/r,resp=r)
def rec(pl,t):
    z=[resol(p,t) for p in pl];return{k:[float(np.mean([q[k] for q in z])),float(np.std([q[k] for q in z]))] for k in z[0]}
def boot(pa,pb,t,n=200):
    i0=len(t);f=lambda p,i:np.mean([np.sqrt(((q[i]-t[i])**2).sum(1).mean()) for q in p]);v=[]
    for _ in range(n):i=rng.integers(0,i0,i0);v.append(100*(1-f(pa,i)/f(pb,i)))
    return[float(np.mean(v)),float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
def main():
    D=data();tr,va,te=split(D);D={k:v[te] for k,v in D.items()};o,c=allpred(D);t=D['tru'];T=np.hypot(*t.T);names=[MC[i] for i in D['pid']];seen=D['pid']!=MC.index('DM_Mv1000');R={}
    M=list(o);OUR='Sloped trees (ours)';Bl='BDT'
    R['n_test']=int(seen.sum());R['rmse']={m:[float(np.mean(v:=[np.sqrt(((p-t)[seen]**2).sum(1).mean()) for p in o[m]])),float(np.std(v))] for m in M}
    R['median_err']={m:[float(np.mean(v:=[np.median(np.hypot(*(p-t)[seen].T)) for p in o[m]])),float(np.std(v))] for m in M}
    for b in M:
        if b!=OUR:R.setdefault('gain_rmse_vs',{})[b]=boot([p[seen] for p in o[OUR]],[p[seen] for p in o[b]],t[seen])
    edges=[50,100,150,200,250,300,400,550];R['edges']=edges;R['res_bins']={m:[rec([p[q] for p in o[m]],t[q]) for a,b in zip(edges,edges[1:]) for q in[seen&(T>a)&(T<b)]] for m in M}
    npe=[0,12,18,24,30,60];R['npv_edges']=npe;R['res_npv']={m:[rec([p[q] for p in o[m]],t[q]) for a,b in zip(npe,npe[1:]) for q in[seen&(T>100)&(D['npv']>=a)&(D['npv']<b)]] for m in M}
    Q=np.array([n.startswith('QCD') for n in names])&(T<50);Sg=np.array([n=='ggH_inv' for n in names]);W=np.array([n.startswith('QCD') for n in names])
    def fake(p,eff=.7):
        m=np.hypot(*p.T);return float((m[Q]>np.quantile(m[Sg],1-eff)).mean())
    R['fake']={m:[float(np.mean(v:=[fake(p) for p in o[m]])),float(np.std(v))] for m in M};R['n_qcd']=int(Q.sum());R['fake_counts']={m:[float(np.mean([fake(p)*Q.sum() for p in o[m]]))] for m in M}
    R['by_process']={n:{m:float(np.mean([np.sqrt(((p-t)[k]**2).sum(1).mean()) for p in o[m]])) for m in M} for n in MC for k in[np.array([x==n for x in names])]}
    reg=region(D);y=sigl(D);w=clsw(D,reg&seen);k=reg&seen;pf=np.hypot(*D['met'][:,0].T);c['PF MET cut']=[pf];R['auc']={};R['rej']={};R['auc_dm']={};R['corr_npv']={};bk=~y&k
    dm=reg&~seen;R['n_dm']=int(dm.sum());R['n_reg']=[int((y&k).sum()),int(bk.sum())]
    for m,L in c.items():
        a,r,d,cr=[],[],[],[]
        for s in L:
            a.append(roc_auc_score(y[k],s[k],sample_weight=w[k]));f,tp,_=roc_curve(y[k],s[k],sample_weight=w[k]);r.append(1/np.interp(.5,tp,f));z=bk|dm;d.append(roc_auc_score(dm[z],s[z],sample_weight=np.where(dm,1,w)[z]));cr.append(np.corrcoef(s[bk],D['npv'][bk])[0,1])
        for n,v in(('auc',a),('rej',r),('auc_dm',d),('corr_npv',cr)):R[n][m]=[float(np.mean(v)),float(np.std(v))]
        if m!='PF MET cut' or 1:
            f,tp,_=roc_curve(y[k],np.mean(L,0)[k],sample_weight=w[k]);g=np.linspace(.02,1,60);R.setdefault('roc',{})[m]=np.interp(g,tp,f).tolist()
    R['real']={}
    for n in('Mu_2016G','Mu_2016H'):
        r=dict(np.load(f'data/p_{n}.npz'));p,_=allpred(r);tt=r['tru'];q=np.hypot(*tt.T);R['real'][n]={'n':int((q>100).sum())}
        R['real'][n]['q100']={m:rec([a[q>100] for a in p[m]],tt[q>100]) for m in M};e=[50,75,100,150,200,400];R['real'][n]['edges']=e
        R['real'][n]['bins']={m:[rec([a[z] for a in p[m]],tt[z]) for x,yv in zip(e,e[1:]) for z in[(q>x)&(q<yv)]] for m in M}
        R['real'][n]['tail']={m:float(np.mean([(np.hypot(*(a-tt)[q>100].T)>80).mean() for a in p[m]])) for m in M}
        R['real'][n]['gain']={b:boot([a[q>100] for a in p[OUR]],[a[q>100] for a in p[b]],tt[q>100]) for b in M if b!=OUR}
    R['side']={};allb=data();tr2,va2,_=split(allb);mb={k:v[va2] for k,v in allb.items()};rb=region(mb)&~sigl(mb);mb={k:v[rb] for k,v in mb.items()};sb=np.mean([predict(p,mb)[1] for p in nets('joint')],0);wb=clsw(mb,np.ones(len(sb),bool));cut=np.quantile(sb,.5);hi=np.quantile(sb,.9)
    for n in('MET_2016G','MET_2016H'):
        r=dict(np.load(f'data/p_{n}.npz'));g=region(r);r={k:v[g] for k,v in r.items()};s=np.mean([predict(p,r)[1] for p in nets('joint')],0);pm=np.mean([predict(p,r)[0] for p in nets('joint')],0)
        e=np.quantile(sb,np.linspace(0,1,11));e[0]=-99;e[-1]=99;h=np.histogram(s,e)[0];hb=np.histogram(sb,e,weights=wb)[0];hb=hb*h[:5].sum()/hb[:5].sum();R['side'][n]={'data':h.tolist(),'pred':hb.tolist(),'n':len(s)}
        fl=s>hi;chk=dict(points_along_jet=r['dphi'][fl]>.5 if False else np.abs(r['dphi'][fl])<.5,pf_calo_disagree=np.abs(np.hypot(*r['met'][fl,0].T)-np.hypot(*r['met'][fl,4].T))/np.hypot(*r['met'][fl,0].T)>.5,pf_puppi_disagree=np.hypot(*(r['met'][fl,0]-r['met'][fl,2]).T)>100)
        R['side'][n]['flagged']=int(fl.sum());R['side'][n]['checks']={k:int(v.sum()) for k,v in chk.items()};ok=~np.any(list(chk.values()),0);R['side'][n]['clean']=int(ok.sum())
        with open(f'results/flagged_{n}.csv','w') as f:
            wr=csv.writer(f);wr.writerow(['run','event','PF_MET','our_MET','leading_jet_pT','score']+list(chk))
            for a in zip(r['run'][fl],r['event'][fl],np.hypot(*r['met'][fl,0].T).round(1),np.hypot(*pm[fl].T).round(1),r['j1'][fl].round(1),s[fl].round(3),*[v.astype(int) for v in chk.values()]):wr.writerow(a)
    json.dump(R,open('results/results.json','w'),indent=1)
    for k in('n_test','rmse','median_err','gain_rmse_vs','fake','fake_counts','n_qcd','auc','rej','auc_dm','n_dm','corr_npv'):print(k,json.dumps(R[k]))
    for n,v in R['real'].items():print(n,v['n'],json.dumps(v['q100']),json.dumps(v['gain']),v['tail'])
    print(json.dumps(R['side']))
if __name__=='__main__':main()
