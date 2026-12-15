import numpy as np
A=dict(np.load('data/p_DY_100.npz'));B=dict(np.load('data/p_Zvv_100.npz'));x=lambda r:(np.hypot(*r['tru'].T)>100)&(np.hypot(*r['tru'].T)<200)
a,b=A['x'][x(A)],B['x'][x(B)];s=np.abs(np.median(a,0)-np.median(b,0))/(b.std(0)+1e-6);o=np.argsort(-s)[:14];print('largest median shifts DY(hidden) vs Znunu [input, shift in sigma]',[(int(i),round(float(s[i]),2)) for i in o])
def corr(r):
    k=x(r);e=(r['tru']-r['met'][:,0])[k];X=r['x'][k];return np.max([np.abs(np.nan_to_num([np.corrcoef(X[:,i],e[:,c])[0,1] for i in range(X.shape[1])])) for c in(0,1)],0),np.nan_to_num([np.corrcoef(X[:,i],np.hypot(*e.T))[0,1] for i in range(X.shape[1])])
ca,ma=corr(A);cb,mb=corr(B);d=np.argsort(-np.abs(ca-cb))[:8];print('linear: input, DY, Znunu',[(int(i),round(float(ca[i]),2),round(float(cb[i]),2)) for i in d]);d=np.argsort(-np.abs(ma-mb))[:8];print('size: ',[(int(i),round(float(ma[i]),2),round(float(mb[i]),2)) for i in d])
from sklearn.ensemble import HistGradientBoostingRegressor as H
t=lambda r:(r['tru']-r['met'][:,0])[x(r)]
def rr(Xa,ya,Xb,yb):return np.mean([np.sqrt(((H(max_iter=200).fit(Xa,ya[:,c]).predict(Xb)-yb[:,c])**2).mean()) for c in(0,1)])
n=len(a)//2;na=x(A);i=np.arange(len(b))[:n]
print('RMSE per axis: fit+test on DY',rr(a[:n],t(A)[:n],a[n:],t(A)[n:]),'fit Znunu test DY',rr(b[:n],t(B)[:n],a[n:],t(A)[n:]),'fit+test Znunu',rr(b[:n],t(B)[:n],b[n:2*n],t(B)[n:2*n]),'raw PF DY',np.sqrt((t(A)[n:]**2).mean()),'raw PF Znunu',np.sqrt((t(B)**2).mean()))
