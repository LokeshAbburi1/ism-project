import sys, os, lzma, json
import numpy as np
head, data = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.bin'), 'rb').read().split(b'\n', 1)
data = lzma.decompress(data)
class Store(dict):
    files = property(lambda s: list(s))
Z, at = Store(), 0
for k, shape, dt in json.loads(head):
    t = np.dtype(dt); n = int(np.prod(shape)) * t.itemsize
    Z[k] = np.frombuffer(np.frombuffer(data[at:at+n], np.uint8).reshape(t.itemsize, -1).T.tobytes(), t).reshape(shape).copy(); at += n
x, obj, raw, met, tru = (Z[k] for k in ('x', 'obj', 'raw', 'met', 'tru'))
print(len(x), 'real CMS collisions (Run2016H, Z to two muons, muons hidden)')

import torch,torch.nn as nn,torch.nn.functional as Fn
def full(nodes,depth):
    I=2**depth-1;f=np.zeros(I,int);c=np.full(I,1e9);leaf=np.zeros(2**depth)
    def go(n,pos,d):
        if d==depth:leaf[pos-I]=nodes[n]['value'];return
        if nodes[n]['is_leaf']:go(n,2*pos+1,d+1);go(n,2*pos+2,d+1) if False else fill(nodes[n]['value'],2*pos+2,d+1);return
        f[pos]=nodes[n]['feature_idx'];c[pos]=nodes[n]['num_threshold'];go(nodes[n]['left'],2*pos+1,d+1);go(nodes[n]['right'],2*pos+2,d+1)
    def fill(v,pos,d):
        if d==depth:leaf[pos-I]=v;return
        fill(v,2*pos+1,d+1);fill(v,2*pos+2,d+1)
    go(0,0,0);return f,c,leaf
class SlopedTrees(nn.Module):
    def __init__(s,gb,mean,std,depth,tau):
        super().__init__();F,Cu,L=[],[],[]
        for o,m in enumerate(gb):
            for p in m._predictors:
                f,c,l=full(p[0].nodes,depth);F.append(f);Cu.append(np.clip((c-mean[f])/std[f],-50,50));z=np.zeros((2**depth,2));z[:,o]=l;L.append(z)
        s.depth=depth;s.register_buffer('f',torch.tensor(np.array(F)));s.cut=nn.Parameter(torch.tensor(np.array(Cu),dtype=torch.float32));s.leaf=nn.Parameter(torch.tensor(np.array(L),dtype=torch.float32))
        s.ltau=nn.Parameter(torch.full((len(F),1),float(np.log(tau))));s.base=nn.Parameter(torch.tensor([float(m._baseline_prediction.item()) for m in gb]))
    def forward(s,x):
        p=torch.sigmoid((x[:,s.f.flatten()].view(len(x),*s.f.shape)-s.cut)/s.ltau.exp());q=x.new_ones(len(x),len(s.f),1)
        for d in range(s.depth):
            a=p[:,:,2**d-1:2**(d+1)-1];q=torch.stack([q*(1-a),q*a],-1).flatten(2)
        return s.base+torch.einsum('btl,tlo->bo',q,s.leaf)
class BridgeTrees(nn.Module):
    def __init__(s,d,T=48,depth=4,out=3):
        super().__init__();s.depth=depth;s.w=nn.Linear(d,T*depth);s.ltau=nn.Parameter(torch.full((T,1),-.3));s.leaf=nn.Parameter(torch.randn(T,2**depth,out)*.02)
    def forward(s,z):
        p=torch.sigmoid(s.w(z).view(len(z),-1,s.depth)/s.ltau.exp());q=z.new_ones(len(z),p.shape[1],1)
        for d in range(s.depth):
            a=p[:,:,d:d+1];q=torch.stack([q*(1-a),q*a],-1).flatten(2)
        return torch.einsum('btl,tlo->bo',q,s.leaf)
class CNN(nn.Module):
    def __init__(s,o=32):
        super().__init__();s.a=nn.Conv2d(4,24,3);s.b=nn.Conv2d(24,32,3,stride=2);s.c=nn.Conv2d(32,48,3,stride=2);s.o=nn.Linear(48*4*6,o)
        e=torch.linspace(-4.5,4.5,16);f=(torch.arange(24)+.5)/24*2*np.pi-np.pi;s.register_buffer('e',e);s.register_buffer('ph',f)
    def image(s,raw):
        p,e,f=raw.unbind(-1);ge=torch.exp(-((e[...,None]-s.e)/.45)**2);df=torch.remainder(f[...,None]-s.ph+np.pi,2*np.pi)-np.pi;gf=torch.exp(-(df/.25)**2);w=torch.log1p(p)*(p>0)
        ch=[w[:,:12],w[:,12:14],w[:,14:16],w[:,16:18]];k=0;o=[]
        for c in ch:n=c.shape[1];o.append(torch.einsum('bn,bne,bnf->bef',c,ge[:,k:k+n],gf[:,k:k+n]));k+=n
        return torch.stack(o,1)/3
    def pad(s,x):return Fn.pad(torch.cat([x[...,-1:],x,x[...,:1]],-1),(0,0,1,1))
    def forward(s,raw):
        x=s.image(raw)
        for l in(s.a,s.b,s.c):x=Fn.gelu(l(s.pad(x)))
        return s.o(x.flatten(1))
class GNN(nn.Module):
    def __init__(s,f=20,h=64,o=32,H=4):
        super().__init__();s.H=H;s.i=nn.Sequential(nn.Linear(f,h),nn.GELU(),nn.Linear(h,h));s.q=nn.ModuleList([nn.Linear(h,3*h) for _ in range(2)]);s.b=nn.ModuleList([nn.Linear(2,H) for _ in range(2)]);s.m=nn.ModuleList([nn.Sequential(nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,h)) for _ in range(2)]);s.n=nn.ModuleList([nn.LayerNorm(h) for _ in range(4)]);s.g=nn.Linear(h,1);s.o=nn.Linear(2*h,o)
    def forward(s,ob):
        k=(ob.abs().sum(-1)>0);h=s.i(ob);B,N,D=h.shape;df=ob[:,:,None,4]*ob[:,None,:,4]+ob[:,:,None,5]*ob[:,None,:,5];de=(ob[:,:,None,3]-ob[:,None,:,3]).abs();ed=torch.stack([df,de/3],-1);off=(~k)[:,None,None,:]*-1e4
        for l in range(2):
            q,y,v=s.q[l](h).view(B,N,3,s.H,D//s.H).permute(2,0,3,1,4);a=(q@y.transpose(-1,-2)/(D/s.H)**.5+s.b[l](ed).permute(0,3,1,2)+off).softmax(-1)
            h=s.n[2*l](h+(a@v).transpose(1,2).reshape(B,N,D));h=s.n[2*l+1](h+s.m[l](h))
        kf=k.float()[...,None];v=(s.g(h)*ob[:,:,:2]*kf).sum(1)
        hk=h*kf;return s.o(torch.cat([hk.sum(1)/kf.sum(1).clamp(min=1),hk.max(1)[0]],-1)),v
class Net(nn.Module):
    def __init__(s,mode,nx,gb=None,mean=None,std=None,depth=4,tau=.12):
        super().__init__();s.mode=mode;s.cnn,s.gnn=CNN(),GNN();s.mlp=nn.Sequential(nn.Linear(nx+64,160),nn.GELU(),nn.Linear(160,96),nn.GELU(),nn.Linear(96,3))
        s.trees=SlopedTrees(gb,mean,std,depth,tau if mode=='joint' else .002) if gb else None
        if s.trees is not None and mode=='stacked':
            for p in s.trees.parameters():p.requires_grad_(False)
        s.bridge=BridgeTrees(nx+64) if mode=='joint' else nn.Sequential(nn.Linear(nx+64,96),nn.GELU(),nn.Linear(96,32),nn.GELU(),nn.Linear(32,3))
    def forward(s,x,ob,raw):
        c=s.cnn(raw);g,v=s.gnn(ob);xc=x.clamp(-6,6);z=torch.cat([xc,c,g],-1);o=s.mlp(z)+s.bridge(z);y=o[:,:2]+v
        if s.trees is not None:y=y+s.trees(x)
        return y,o[:,2]

class Saved:
    def __init__(s, n): s.n = n
def load(name):
    W = {k[len('w/' + name) + 1:]: torch.tensor(Z[k]) for k in Z.files if k.startswith('w/' + name + '/')}
    mode = name.split('_')[0]
    net = Net(mode, x.shape[1])
    if mode != 'nn':
        t = SlopedTrees([], np.zeros(1), np.ones(1), 4, .12)
        t.f = W['trees.f']; t.cut = nn.Parameter(W['trees.cut']); t.leaf = nn.Parameter(W['trees.leaf']); t.ltau = nn.Parameter(W['trees.ltau']); t.base = nn.Parameter(W['trees.base'])
        net.trees = t
    net.load_state_dict(W)
    return net.to(dev).eval()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('running on', dev)

def predict(net):
    out = []
    with torch.no_grad():
        for k in range(0, len(x), 512):
            a = [torch.tensor(q[k:k+512]).float().to(dev) for q in (x, obj, raw)]
            out.append(net(*a)[0].cpu().numpy())
    return met[:, 0] + 50 * np.concatenate(out)
err = lambda p: np.hypot(*(p - tru).T)
rms = lambda e: float(np.sqrt((e ** 2).mean()))
E = {'PF MET': [err(met[:, 0])], 'PUPPI MET': [err(met[:, 1])], 'Ordinary BDT (saved)': [Z['bdt_err']]}
for mode, label in (('nn', 'CNN + GNN'), ('stacked', 'Slope off'), ('joint', 'Sloped BDT + CNN + GNN')):
    E[label] = [err(predict(load(f'{mode}_{i}'))) for i in range(3)]
for m, v in E.items():
    r = np.mean([rms(e) for e in v]); print(f'{m:26s} RMS error {r:6.2f} GeV   {100 * (1 - r / rms(E["PF MET"][0])):5.1f}% below PF MET')

import matplotlib.pyplot as plt
b = np.arange(0, 121, 4)
for m, c in (('PF MET', 'k'), ('Ordinary BDT (saved)', 'r'), ('Sloped BDT + CNN + GNN', 'b')):
    plt.stairs(np.mean([np.histogram(e, b)[0] for e in E[m]], 0), b, color=c, label=m)
plt.yscale('log'); plt.xlabel('Error in MET [GeV]'); plt.ylabel('Collisions / 4 GeV'); plt.legend(); plt.savefig('error_plot.png', dpi=150); print('saved error_plot.png')

i = int(sys.argv[1]) if len(sys.argv) > 1 else 25
net = load('joint_0')
with torch.no_grad():
    p = met[i, 0] + 50 * net(*[torch.tensor(q[i:i+1]).float().to(dev) for q in (x, obj, raw)])[0].cpu().numpy()[0]
for n, v in (('true', tru[i]), ('PF MET', met[i, 0]), ('model', p)):
    print(f'{n:8s}{np.hypot(*v):7.1f} GeV    off by {np.hypot(*(v - tru[i])):5.1f} GeV')

net = load('joint_0')
P, C = net(*[torch.tensor(q[:256]).float().to(dev) for q in (x, obj, raw)])
loss = Fn.smooth_l1_loss(P, torch.tensor((tru[:256] - met[:256, 0]) / 50).float().to(dev), beta=.3)
loss.backward()
for part in ('trees', 'bridge', 'cnn', 'gnn'):
    print(f'error reaching {part:7s}', round(sum(float(q.grad.abs().sum()) for n, q in net.named_parameters() if n.startswith(part) and q.grad is not None), 3))
print('slope width tau (median):', round(float(net.trees.ltau.exp().median()), 4), ' started at 0.12')
