import json,numpy as np
S=json.load(open('samples.json'));M=['PF','RawPF','PUPPI','RawPUPPI','Calo','Tk','Chs']
def xy(pt,phi):return np.stack([pt*np.cos(phi),pt*np.sin(phi)],-1)
def load(name):
    d=dict(np.load(f'data/{name}.npz'));cut={};n0=len(d['run']);cut['downloaded']=n0
    j=d['jet'];good=d['flag'].all(1);cut['pass quality filters']=int(good.sum())
    mu=d['muon'].copy();inv=np.zeros((n0,2),np.float32)
    isZ=name.startswith(('DY','Mu_'))
    if isZ:
        p,e,f=mu[:,:,0],mu[:,:,1],mu[:,:,2]
        m=np.sqrt(np.maximum(0,2*p[:,0]*p[:,1]*(np.cosh(e[:,0]-e[:,1])-np.cos(f[:,0]-f[:,1]))))
        ok=(p[:,0]>25)&(p[:,1]>15)&(mu[:,:,3]>0).all(1)&(mu[:,:,4]<.25).all(1)&(mu[:,0,5]*mu[:,1,5]<0)&(m>76)&(m<106)&(d['electron'][:,0,0]<15)
        good&=ok;cut['clean Z to two muons']=int(good.sum());v=xy(p,f);inv=v.sum(1)
        dr=np.stack([np.hypot(j[:,:,1]-e[:,[k]],(j[:,:,2]-f[:,[k]]+np.pi)%(2*np.pi)-np.pi) for k in(0,1)]).min(0)
        j=j.copy();j[dr<.4]=0
        o=np.argsort(-j[:,:,0],1,kind='stable');j=np.take_along_axis(j,o[:,:,None],1)
    j=np.where((j[:,:,[0]]>20)&(j[:,:,[10]]>=2),j,0)
    o=np.argsort(-j[:,:,0],1,kind='stable');j=np.take_along_axis(j,o[:,:,None],1)
    good&=j[:,0,0]>30;cut['at least one jet above 30 GeV']=int(good.sum())
    met=xy(d['met'][:,:,0],d['met'][:,:,1]);se=d['met'][:,:,2].copy()
    if isZ:
        met[:,4]+=inv
        for k in(0,1,2,3,5,6):met[:,k]+=inv;se[:,k]=np.maximum(1,se[:,k]-mu[:,:2,0].sum(1))
        mu=np.zeros_like(mu)
    tru=(xy(d['gen'][:,0],d['gen'][:,1]) if 'gen' in d else np.zeros((n0,2),np.float32))+(inv if isZ else 0)
    cxx,cxy,cyy=d['ev'][:,1],d['ev'][:,2],d['ev'][:,3];a=met[:,0];det=np.maximum(cxx*cyy-cxy**2,1e-3);ev=d['ev'].copy();ev[:,9:]=0;ev[:,0]=np.clip((a[:,0]**2*cyy-2*a[:,0]*a[:,1]*cxy+a[:,1]**2*cxx)/det,0,1e5);d['ev']=ev
    ph=np.arctan2(met[:,0,1],met[:,0,0]);c,s=np.cos(ph)[:,None],np.sin(ph)[:,None]
    rot=lambda v:np.stack([c*v[...,0]+s*v[...,1],-s*v[...,0]+c*v[...,1]],-1) if v.ndim==3 else np.stack([c[:,0]*v[:,0]+s[:,0]*v[:,1],-s[:,0]*v[:,0]+c[:,0]*v[:,1]],-1)
    met=rot(met);tru=rot(tru);J=j[:,:,0]>0
    obj=[];typ=[]
    def add(a,t,extra):
        dphi=(a[:,:,2]-ph[:,None]+np.pi)%(2*np.pi)-np.pi;p=a[:,:,0];q=xy(p,dphi)
        obj.append(np.concatenate([q/50,np.log1p(p)[...,None],a[:,:,[1]],np.cos(dphi)[...,None],np.sin(dphi)[...,None],extra,np.broadcast_to(np.eye(5)[t],(*p.shape,5))],-1)*(p>0)[...,None]);typ.append((p,a[:,:,1],dphi));return q
    jq=add(j,0,np.stack([j[:,:,5],j[:,:,6],j[:,:,7],j[:,:,8],j[:,:,9],j[:,:,11]/7,j[:,:,4],j[:,:,13]/50,j[:,:,3]/np.maximum(1,j[:,:,0])],-1))
    z=lambda a:np.concatenate([a[:,:,3:5],np.zeros((*a.shape[:2],7),np.float32)],-1)
    ph_=d['photon'];el=d['electron']
    mu=mu*((mu[:,:,[0]]>10)&(mu[:,:,[3]]>0));el=el*((el[:,:,[0]]>10)&(el[:,:,[3]]>=2));ph_=ph_*((ph_[:,:,[0]]>20)&(ph_[:,:,[3]]>=1))
    mq=add(mu,1,z(mu));eq=add(el,2,z(el));gq=add(ph_,3,z(ph_))
    mp=np.hypot(met[...,0],met[...,1]);ext=np.zeros((*mp.shape,9),np.float32);ext[:,np.arange(7),np.arange(7)]=1;ext[...,7]=np.log1p(se)/8
    obj.append(np.concatenate([met/50,np.log1p(mp)[...,None],0*mp[...,None],(met[...,0]/np.maximum(mp,1e-3))[...,None],(met[...,1]/np.maximum(mp,1e-3))[...,None],ext,np.broadcast_to(np.eye(5)[4],(*mp.shape,5))],-1))
    ob=np.concatenate(obj,1).astype(np.float32);P=np.concatenate([t[0] for t in typ],1);E=np.concatenate([t[1] for t in typ],1);F=np.concatenate([t[2] for t in typ],1)
    pj=j[:,:,0];ce=np.abs(j[:,:,1])<2.5;pu=j[:,:,11]>=4
    sm=lambda mask:(jq*mask[...,None]).sum(1)
    hl=[met.reshape(n0,-1),np.log1p(se),(met[:,1:]-met[:,:1]).reshape(n0,-1),jq[:,:4].reshape(n0,-1),j[:,:4,1],j[:,:3,5:10].reshape(n0,-1),sm(J),sm(J&ce),sm(J&~ce),sm(J&(pj<50)&~pu),sm(J&(pj>50)),pj.sum(1)[:,None],J.sum(1)[:,None],mq.sum(1),eq.sum(1),gq.sum(1),np.log1p(np.abs(d['ev'][:,:5])),d['ev'][:,5:],np.cos(F[:,:3]).min(1)[:,None],np.cos(F[:,:4]).max(1)[:,None]]
    x=np.nan_to_num(np.concatenate(hl,1)).astype(np.float32)
    nl=((mu[:,:,0]>0).sum(1)+(el[:,:,0]>0).sum(1));dmin=np.where(J[:,:4],np.abs(F[:,:4]),9).min(1)
    r=dict(x=x,obj=ob,raw=np.stack([P,E,F],-1).astype(np.float32),met=met.astype(np.float32),tru=tru.astype(np.float32),npv=d['ev'][:,5],nl=nl.astype(np.int8),j1=pj[:,0],dphi=dmin.astype(np.float32),event=d['event'],w=d.get('w',np.ones(n0,np.float32)),run=d['run'])
    r={k:v[good] for k,v in r.items()};cut['nread']=int(d['nread']);return r,cut
if __name__=='__main__':
    tab={};P=[]
    for n,(i,_,k) in S.items():
        r,cut=load(n);tab[n]=cut;np.savez(f'data/p_{n}.npz',**r);print(n,cut,r['x'].shape,np.isfinite(r['x']).all(),flush=True)
    json.dump(tab,open('results/cutflow.json','w'),indent=1)
