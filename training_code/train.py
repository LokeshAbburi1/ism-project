import sys,json,time,os,numpy as np,torch,pickle
from sklearn.ensemble import HistGradientBoostingRegressor as HR,HistGradientBoostingClassifier as HC
from model import Net
S=json.load(open('samples.json'));MC=[n for n,v in S.items() if v[2]=='mc'];SIG=('ggH_inv','VBF_inv');dev='mps' if torch.backends.mps.is_available() else 'cpu';SC=50.
def data():
    L=[np.load(f'data/p_{n}.npz') for n in MC];D={}
    for key in('x','obj','raw','met','tru','npv','nl','j1','dphi','event'):
        D[key]=np.concatenate([(a.astype(np.float16) if key in('obj','raw') else a) for a in(r[key] for r in L)])
    D['pid']=np.concatenate([np.full(len(r['npv']),i) for i,r in enumerate(L)]);return D
def split(D):
    h=(D['event']*2654435761%1000);new=D['pid']==MC.index('DM_Mv1000')
    return (h<700)&~new,(h>=700)&(h<800)&~new,(h>=800)|new
def region(D):return (np.hypot(*D['met'][:,0].T)>200)&(D['nl']==0)&(D['j1']>100)
def sigl(D):return np.isin(D['pid'],[MC.index(s) for s in SIG])
def clsw(D,m):
    w=np.zeros(len(D['x']),np.float32);s=sigl(D)&m;grp={'Zvv':.6,'Wlv':.3,'TT':.07,'QCD':.02,'DY':.01}
    w[s]=1/max(1,s.sum())
    for g,f in grp.items():
        q=m&np.isin(D['pid'],[i for i,n in enumerate(MC) if n.startswith(g)])
        if q.sum():w[q]=f/q.sum()
    return w*m.sum()/2
def main():
    os.makedirs('results',exist_ok=True);D=data();tr,va,te=split(D);X=D['x'];mean,std=X[tr].mean(0),X[tr].std(0)+1e-3
    T=(D['tru']-D['met'][:,0])/SC;R=region(D);y=sigl(D);print(len(X),tr.sum(),va.sum(),te.sum(),'region',R[tr].sum(),flush=True)
    pickle.dump((mean,std),open('results/norm.pkl','wb'));small=tr.copy();idx=np.where(tr)[0]
    if not os.path.exists('results/gb.pkl'):
        rng=np.random.default_rng(0);t0=time.time()
        gbs=[HR(max_iter=1500,learning_rate=.1,max_leaf_nodes=63,min_samples_leaf=60,l2_regularization=1.,early_stopping=True,validation_fraction=.08,n_iter_no_change=20,random_state=0).fit(X[tr],T[tr,k]) for k in(0,1)]
        gbc=HC(max_iter=400,learning_rate=.06,max_leaf_nodes=31,min_samples_leaf=40,early_stopping=True,validation_fraction=.1,random_state=0);q=tr&R;gbc.fit(X[q],y[q],sample_weight=clsw(D,q)[q])
        gbt=[HR(max_iter=120,learning_rate=.12,max_depth=4,max_leaf_nodes=16,min_samples_leaf=80,early_stopping=False,random_state=0).fit(X[tr],T[tr,k]) for k in(0,1)]
        pickle.dump((gbs,gbc,gbt),open('results/gb.pkl','wb'));print('trees',time.time()-t0,[m.n_iter_ for m in gbs],flush=True)
    gbs,gbc,gbt=pickle.load(open('results/gb.pkl','rb'))
    xt=torch.from_numpy(((X-mean)/std).astype(np.float32));ob=torch.from_numpy(D.pop('obj'));rw=torch.from_numpy(D.pop('raw'));Tt=torch.tensor(T).float();yt=torch.tensor(y).float();wt=torch.tensor(clsw(D,tr&R)+clsw(D,va&R)).float();npv=torch.tensor((D['npv']-D['npv'].mean())/D['npv'].std()).float();Rt=torch.tensor(R)
    def run(mode,seed,epochs=int(os.environ.get('EPOCHS',10)),B=2048):
        tag=f'{mode}_{seed}'
        if os.path.exists(f'results/{tag}.pt'):return
        torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Net(mode,X.shape[1],None if mode=='nn' else gbt,mean,std).to(dev)
        slow=[p for n,p in net.named_parameters() if n.startswith('trees.') and p.requires_grad];fast=[p for n,p in net.named_parameters() if not n.startswith('trees.') and p.requires_grad]
        opt=torch.optim.AdamW([{'params':fast,'lr':1.5e-3,'weight_decay':1e-3}]+([{'params':slow,'lr':4e-4,'weight_decay':0}] if slow else []));n=len(idx)//B;sched=torch.optim.lr_scheduler.OneCycleLR(opt,[g['lr'] for g in opt.param_groups],total_steps=n*epochs,pct_start=.15)
        hub=torch.nn.functional.smooth_l1_loss;bce=torch.nn.functional.binary_cross_entropy_with_logits;best=9;hist=[];t0=time.time();cR=np.where(tr&R)[0]
        def loss(i):
            xb,tb=xt[i].to(dev),Tt[i].to(dev);p,c=net(xb,ob[i].float().to(dev),rw[i].float().to(dev));L=hub(p,tb,beta=.3);w=wt[i].to(dev);C=(bce(c,yt[i].to(dev),reduction='none')*w).sum()/w.sum().clamp(min=1e-6)
            b=Rt[i].to(dev)&(yt[i].to(dev)<.5);f=b.float();nb=f.sum().clamp(min=2);q=torch.sigmoid(c)*f;u=npv[i].to(dev)*f;mq,mu=q.sum()/nb,u.sum()/nb
            cov=((q-mq*f)*(u-mu*f)).sum()/nb;sh=(cov/((((q-mq*f)**2).sum()/nb).sqrt()+1e-3)/((((u-mu*f)**2).sum()/nb).sqrt()+1e-3))**2
            return L,C,sh
        vi=np.where(va)[0]
        for ep in range(epochs):
            net.train();pm=rng.permutation(idx);tl=0.
            for s in range(n):
                i=torch.from_numpy(np.concatenate([pm[s*B:(s+1)*B-512],rng.choice(cR,512)]));L,C,sh=loss(i);l=L+.05*C+.02*sh;opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step();tl+=float(L.detach()) if s%20==0 else 0
            net.eval()
            with torch.no_grad():v=np.mean([[float(q) for q in loss(torch.from_numpy(vi[k:k+8192]))[:2]] for k in range(0,len(vi),8192)],0)
            tau=float(net.trees.ltau.exp().median()) if net.trees is not None else 0
            hist.append([tl/max(1,(n+19)//20),*map(float,v),tau]);print(tag,ep,[round(q,5) for q in hist[-1]],f'{time.time()-t0:.0f}s',flush=True)
            s=v[0]+.05*v[1]
            if s<best:best=s;torch.save(net.state_dict(),f'results/{tag}.tmp')
        os.replace(f'results/{tag}.tmp',f'results/{tag}.pt');json.dump(hist,open(f'results/{tag}.json','w'))
    for seed in range(int(os.environ.get('SEEDS',3))):
        for mode in('joint','stacked','nn'):run(mode,seed)
if __name__=='__main__':main()
