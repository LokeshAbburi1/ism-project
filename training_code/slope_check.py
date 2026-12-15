import numpy as np,torch,pickle
from model import Net
mean,std=pickle.load(open('results/norm.pkl','rb'));_,_,gbt=pickle.load(open('results/gb.pkl','rb'))
D=np.load('data/p_Zvv_200.npz');s=slice(0,512);x=torch.tensor((D['x'][s]-mean)/std).float();o=torch.tensor(D['obj'][s]).float();w=torch.tensor(D['raw'][s]).float();t=torch.tensor((D['tru'][s]-D['met'][s,0])/50).float()
for mode in('joint','stacked'):
    n=Net(mode,x.shape[1],gbt,mean,std);a={k:v.clone() for k,v in n.state_dict().items()};n.load_state_dict(torch.load(f'results/{mode}_0.pt',map_location='cpu'));b=n.state_dict();print('==',mode)
    for k in a:
        if 'tree' in k or 'bridge' in k:
            if a[k].is_floating_point() and not torch.equal(a[k],b[k]):print('  moved',k,tuple(a[k].shape),'mean |change|',float((a[k]-b[k]).abs().mean()),'initial size',float(a[k].abs().mean()))
            elif a[k].is_floating_point():print('  fixed',k)
    p,c=n(x,o,w);torch.nn.functional.smooth_l1_loss(p,t,beta=.3).backward()
    for g in{k.split('.')[0] for k,_ in n.named_parameters()}:print('  gradient size',g,sum(float(q.grad.abs().sum()) for k,q in n.named_parameters() if k.startswith(g+'.') and q.grad is not None))
