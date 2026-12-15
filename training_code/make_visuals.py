import json,base64,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R=json.load(open('results/results.json'));E=np.load('results/real_errors.npz');H=R['real']['Mu_2016H'];OUR='Sloped trees (ours)'
plt.rcParams.update({'font.family':['Arial','Helvetica','sans-serif'],'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','font.size':13,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.minor.visible':True,'ytick.minor.visible':True,'xtick.major.size':9,'ytick.major.size':9,'xtick.minor.size':5,'ytick.minor.size':5,'legend.frameon':True,'legend.fancybox':False,'legend.edgecolor':'k','legend.framealpha':1,'legend.fontsize':11,'axes.linewidth':1,'xaxis.labellocation':'right','yaxis.labellocation':'top','savefig.dpi':160})
S={'PF MET':('k','s','PF MET'),'PUPPI MET':('0.5','^','PUPPI MET'),'BDT':('r','o','BDT'),'CNN+GNN':('g','v','CNN+GNN'),'Frozen trees + CNN+GNN':('m','D','slope off'),OUR:('b','o','sloped BDT + CNN + GNN')};M=list(S);four=['PF MET','PUPPI MET','BDT',OUR]
def tag(a,s):a.set_title(s,loc='left',fontsize=12)
def save(f,n):f.savefig(f'figures/{n}.png',bbox_inches='tight');f.savefig(f'figures/{n}.pdf',bbox_inches='tight');plt.close(f)
def ratio():f,(a,b)=plt.subplots(2,1,figsize=(6.4,6.2),sharex=True,gridspec_kw=dict(height_ratios=[3,1],hspace=.06));return f,a,b
import os;os.makedirs('figures',exist_ok=True)
for x in os.listdir('figures'):os.remove('figures/'+x)
SL={};sec=None
for l in open('results/slope_effect.txt'):
    if l.startswith('   vs'):
        c=l[6:30].strip();n=l[30:46].strip();p=l[46:].replace('%','').split();SL[sec,c,n]=(float(p[0]),float(p[2]),float(p[4]))
    elif l.strip():sec=l.split()[0]
NAMES=[('RMS error','RMS error'),('median error','median error'),('width along','width, along'),('width across','width, across'),('errors >80 GeV','errors > 80 GeV')]
f,a=plt.subplots(figsize=(5.4,4));x=np.linspace(-1,1,600);a.plot(x,x>0,'r',lw=1.6,label='ordinary BDT split');a.plot(x,1/(1+np.exp(-x/.118)),'b',lw=1.6,label=r'sloped split ($\tau$ = 0.118)');a.set_ylim(-.15,1.35);a.set_xlim(-1,1);a.set_xlabel('x - cut');a.set_ylabel('answer (no = 0, yes = 1)');a.legend(loc='upper left');save(f,'0a_slope')
for k,n,t in(('Mu_2016H','0b_slope_real','Run2016H data'),('simulation','0c_slope_simulation','Simulation')):
    f,a=plt.subplots(figsize=(6.6,4.2))
    for c,col,mk,dy,l in(('BDT','r','o',.13,'compared with ordinary BDT'),('Frozen trees + CNN+GNN','m','D',-.13,'compared with same model, but with slope off')):
        for i,(q,_) in enumerate(NAMES):v,lo,hi=SL[k,c,q];a.errorbar(v,dy-i,xerr=[[v-lo],[hi-v]],fmt=mk,color=col,ms=6,lw=1.2,label=l if i==0 else None)
    a.axvline(0,color='k',lw=1,ls='--');a.set_yticks([-i for i in range(5)],[b for _,b in NAMES]);a.tick_params(axis='y',which='minor',length=0);a.set_ylim(-4.6,1.5);a.set_xlabel('% better with sloped BDT + CNN + GNN');a.legend(loc='upper right');tag(a,t);save(f,n)
f,a,b=ratio();e=np.linspace(0,120,31);mid=(e[1:]+e[:-1])/2;ref=None
for m in('PF MET','BDT',OUR):
    h=np.mean([np.histogram(q,e)[0] for q in np.atleast_2d(E[m])],0);ref=h if ref is None else ref;c=S[m][0];a.stairs(h,e,color=c,lw=1.4,ls='--' if m=='PUPPI MET' else '-',label=f'{S[m][2]} (RMS {np.mean([np.sqrt((q**2).mean()) for q in np.atleast_2d(E[m])]):.1f} GeV)');b.stairs(h/np.maximum(ref,1),e,color=c,lw=1.4,ls='--' if m=='PUPPI MET' else '-')
a.set_yscale('log');a.set_ylim(5,3000);a.legend();a.set_ylabel('Collisions / 4 GeV');b.set_ylim(0,2.4);b.set_ylabel('Ratio to PF');b.set_xlabel('Errors in MET (GeV)');b.set_xlim(0,120);tag(a,f'Run2016H, hidden $Z\\to\\mu\\mu$');save(f,'1_error_real_data')
def curves(n,Y,ed,xl,t,hi):
    f,a=plt.subplots(figsize=(6.4,4.8));ed=np.array(ed,float);x=(ed[1:]+ed[:-1])/2
    for i,m in enumerate(four):c,k,l=S[m];a.errorbar(x+(i-1.5)*(ed[-1]-ed[0])*.004,[q['perp'][0] for q in Y[m]],fmt=k,color=c,ms=7,label=l,mfc='w' if m=='PUPPI MET' else c,lw=1,ls=':' if m!=OUR else '-')
    a.set_ylim(10,hi);a.set_xlabel(xl);a.set_ylabel(r'$\sigma(u_\perp)$ [GeV]');a.legend(ncol=2);tag(a,t);save(f,n)
curves('2_resolution_real_data',H['bins'],H['edges'],r'True $p_T$ [GeV]',r'Run2016H, hidden $Z\to\mu\mu$',32)
curves('3_resolution_pileup',R['res_npv'],[6]+R['npv_edges'][1:-1]+[42],'Reconstructed vertices','Simulation, true MET > 100 GeV',36)
f,a=plt.subplots(figsize=(6.4,4));n=[R['fake_counts'][m][0] for m in M]
for i,m in enumerate(M):a.errorbar(n[i],-i,xerr=np.sqrt(n[i]),fmt=S[m][1],color=S[m][0],ms=8,capsize=3)
a.set_yticks([-i for i in range(6)],[S[m][2] for m in M]);a.tick_params(axis='y',which='minor',length=0);a.set_xlim(0,52);a.set_ylim(-5.6,.6);a.set_xlabel(f'Fake signals in {R["n_qcd"]:,} multijet events');tag(a,'Simulation');save(f,'4_fake_signals')
f,ax=plt.subplots(1,2,figsize=(8.6,4),sharey=True,gridspec_kw=dict(wspace=.08))
for i,m in enumerate(M):
    ax[0].plot(R['by_process']['DM_Mv1000'][m],-i,S[m][1],color=S[m][0],ms=8);k='PF MET cut' if m=='PF MET' else m
    if k in R['auc_dm']:v,s=R['auc_dm'][k];ax[1].errorbar(v,-i,xerr=s,fmt=S[m][1],color=S[m][0],ms=8,capsize=3)
ax[0].set_yticks([-i for i in range(6)],[S[m][2] for m in M]);ax[0].set_xlim(28,54);ax[0].set_ylim(-5.6,.6);ax[0].set_xlabel('MET error, rms (GeV)');ax[1].set_xlim(.45,.78);ax[1].axvline(.5,color='k',ls=':',lw=1);ax[1].set_xlabel('Recognition (AUC)')
for q in ax:q.tick_params(axis='y',which='minor',length=0)
tag(ax[0],'');ax[1].text(1,1.015,'Simulated WIMP model not in training',transform=ax[1].transAxes,ha='right',va='bottom',fontsize=13);save(f,'5_unseen_wimp_model')
v=R['side']['MET_2016H'];d,p=np.array(v['data']),np.array(v['pred']);f,a,b=ratio();e=np.arange(11)+.5;x=np.arange(10)+1
a.stairs(p,e,fill=True,color='#b9cfe6',label='Predicted background');a.errorbar(x,d,np.sqrt(d),fmt='ko',ms=6,label='Data');a.axvline(5.5,color='k',ls=':',lw=1);a.text(5.4,2060,'sets scale',ha='right',fontsize=12);a.set_ylim(0,2300);a.legend(loc='upper right');a.set_ylabel('Collisions');b.errorbar(x,d/p,np.sqrt(d)/p,fmt='ko',ms=6);b.axhline(1,color='k',lw=1);b.axvline(5.5,color='k',ls=':',lw=1);b.set_ylim(.3,1.8);b.set_xlim(.5,10.5);b.set_ylabel('Data / prediction');b.set_xlabel('Signal score, in tenths (low to high)');b.xaxis.set_minor_locator(plt.NullLocator());b.set_xticks(x);tag(a,'Run2016H');save(f,'6_sideband')
cap=['An ordinary split has no slope to learn from. This one does.','Gain from the sloped BDT system, real data.','Same, in simulation.','Error on real data.','Sideways resolution, real data.','Sideways resolution with pileup.','Fake signals. The ordinary BDT has the fewest.','WIMP model not used in training: measured better, recognized worse than a PF MET cut.','Background check. It does not match, so no signal is claimed.']
fs=sorted(x for x in os.listdir('figures') if x.endswith('.png'));assert len(fs)==len(cap);im=lambda x:'data:image/png;base64,'+base64.b64encode(open('figures/'+x,'rb').read()).decode()
open('comparison.html','w').write("""<title>Results</title><style>
/* Layout: one column of plots on white */
:root{--ink:#000;--paper:#fff}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.4 Arial,Helvetica,sans-serif;padding-block:28px 50px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}main{max-width:620px}h1{font-size:22px;margin:0 0 18px}figure{margin:0 0 34px}img{display:block;max-width:100%}figcaption{margin-top:4px}
</style><main><h1>Results</h1>"""+''.join(f'<figure><img src="{im(x)}" width="{600 if "unseen" in x else 520}" alt="{c}"><figcaption>{i+1}. {c}</figcaption></figure>' for i,(x,c) in enumerate(zip(fs,cap)))+f'<p>{H["n"]:,} real collisions, Z to muons with the muons hidden. Bars in 2 and 3 are 95% ranges. Seen once before a data leak was fixed. See README for limits.</p></main>')
