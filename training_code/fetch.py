import os,json,ssl,sys,time,certifi,urllib.request
os.environ['SSL_CERT_FILE']=certifi.where()
import numpy as np,uproot,awkward as ak
from concurrent.futures import ThreadPoolExecutor,as_completed
CTX=ssl.create_default_context(cafile=certifi.where())
S=json.load(open('samples.json'))
NJ,NL=12,2
MET=['MET','RawMET','PuppiMET','RawPuppiMET','CaloMET','TkMET','ChsMET']
JF=['pt','eta','phi','mass','rawFactor','chHEF','neHEF','chEmEF','neEmEF','muEF','jetId','puId','btagDeepFlavB','nConstituents']
FL=['goodVertices','globalSuperTightHalo2016Filter','HBHENoiseFilter','HBHENoiseIsoFilter','EcalDeadCellTriggerPrimitiveFilter','BadPFMuonFilter','eeBadScFilter']
LF={'Muon':['pt','eta','phi','tightId','pfRelIso04_all','charge'],'Electron':['pt','eta','phi','cutBased','pfRelIso03_all','charge'],'Photon':['pt','eta','phi','cutBased','pfRelIso03_all']}
def rec(i):
    for k in range(4):
        try:return json.load(urllib.request.urlopen(f'https://opendata.cern.ch/api/records/{i}',timeout=60,context=CTX))['metadata']
        except Exception as e: time.sleep(5);err=e
    raise err
def pad(a,n):return ak.to_numpy(ak.fill_none(ak.pad_none(a,n,clip=True),0)).astype(np.float32)
def one(url,mc):
    br=[f'{m}_{v}' for m in MET for v in('pt','phi','sumEt')]+['Jet_'+v for v in JF]+[f'{k}_{v}' for k,L in LF.items() for v in L]+['MET_significance','MET_covXX','MET_covXY','MET_covYY','MET_sumPtUnclustered','PV_npvs','PV_npvsGood','fixedGridRhoFastjetAll','fixedGridRhoFastjetCentralNeutral','SoftActivityJetHT','SoftActivityJetHT2','SoftActivityJetHT5','SoftActivityJetHT10','run','event']+['Flag_'+f for f in FL]
    if mc: br+=['GenMET_pt','GenMET_phi','genWeight','Pileup_nTrueInt']
    else: br+=['HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ','HLT_PFMETNoMu120_PFMHTNoMu120_IDTight']
    for k in range(4):
        try:
            t=uproot.open(url+':Events');have=set(t.keys());a=t.arrays([b for b in br if b in have],library='ak',entry_stop=(60000 if mc else 150000));break
        except Exception as e:
            if k==3: print('skip',url[-40:],type(e).__name__,flush=True);return None
            time.sleep(4*(k+1))
    n=len(a);o={}
    o['met']=np.stack([np.stack([np.asarray(a[m+'_pt']),np.asarray(a[m+'_phi']),np.asarray(a[m+'_sumEt'])],1) for m in MET],1).astype(np.float32)
    o['jet']=np.stack([pad(a['Jet_'+v],NJ) for v in JF],2);o['nj']=ak.to_numpy(ak.num(a['Jet_pt'])).astype(np.int16)
    for k,L in LF.items(): o[k.lower()]=np.stack([pad(a[f'{k}_{v}'],NL) for v in L],2)
    o['ev']=np.stack([np.asarray(a[v]).astype(np.float32) for v in['MET_significance','MET_covXX','MET_covXY','MET_covYY','MET_sumPtUnclustered','PV_npvs','PV_npvsGood','fixedGridRhoFastjetAll','fixedGridRhoFastjetCentralNeutral','SoftActivityJetHT','SoftActivityJetHT2','SoftActivityJetHT5','SoftActivityJetHT10']],1)
    o['flag']=np.stack([np.asarray(a['Flag_'+f]) if 'Flag_'+f in have else np.ones(n,bool) for f in FL],1)
    o['run']=np.asarray(a['run']).astype(np.int32);o['event']=np.asarray(a['event']).astype(np.int64)
    if mc:
        o['gen']=np.stack([np.asarray(a['GenMET_pt']),np.asarray(a['GenMET_phi'])],1).astype(np.float32);o['w']=np.sign(np.asarray(a['genWeight'])).astype(np.float32);o['npu']=np.asarray(a['Pileup_nTrueInt']).astype(np.float32)
    else:
        for h in('HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ','HLT_PFMETNoMu120_PFMHTNoMu120_IDTight'):o[h]=np.asarray(a[h]) if h in have else np.zeros(n,bool)
        mu=o['muon'];keep=(o['HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ']&(mu[:,0,0]>25)&(mu[:,1,0]>15)) if 'DoubleMuon' in url else (o['HLT_PFMETNoMu120_PFMHTNoMu120_IDTight']&(o['met'][:,0,0]>150))
        o={k:v[keep] for k,v in o.items()}
    return n,o
os.makedirs('data',exist_ok=True)
for name in (sys.argv[1:] or S):
    r,N,kind=S[name];p=f'data/{name}.npz'
    if os.path.exists(p):continue
    m=rec(r);urls=[f['uri'].replace('root://eospublic.cern.ch//','https://opendata.cern.ch/') for x in m['_file_indices'] for f in x['files']]
    sz=[f['size'] for x in m['_file_indices'] for f in x['files']];per=m['distribution']['number_events']/len(urls)
    ordr=np.random.default_rng(1).permutation(len(urls));take=max(1,int(np.ceil(N/min(per,60000 if kind=='mc' else 150000))));got=0;out=[];t0=time.time()
    ordr=sorted(ordr,key=lambda i:abs(sz[i]-np.median(sz)))[:take*3] if len(urls)>6 else list(ordr)
    it=iter(ordr)
    with ThreadPoolExecutor(6) as ex:
        fut={ex.submit(one,urls[i],kind=='mc') for _,i in zip(range(min(6,take)),it)}
        while fut:
            d=next(as_completed(fut));fut.remove(d);q=d.result()
            if q: got+=q[0];out.append(q[1])
            if got+len(fut)*min(per,60000 if kind=='mc' else 150000)<N:
                i=next(it,None)
                if i is not None: fut.add(ex.submit(one,urls[i],kind=='mc'))
    cap=None
    o={k:np.concatenate([x[k] for x in out]) for k in out[0]};o['nread']=np.array(got)
    np.savez(p,**o);print(name,got,'read',len(o['run']),'kept',f'{time.time()-t0:.0f}s',f'{os.path.getsize(p)/1e6:.0f}MB',m['title'][:60],flush=True)
