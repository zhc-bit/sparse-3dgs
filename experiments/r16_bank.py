"""R16 calibrated paths, real-anchor retention and parent depth; independent of evaluation."""
from .r14_field import *
from .r16_cache import anchor_frame
def cached(n,c):
    root=folder('R16')/'16A'/f'scan{n}';a=io.read(root/'sealed.json')
    loc=root/f'cam{c}';h=io.read(io.verified(loc/'verified.json',a['files'][str(c)]))
    for key,sha in h['files'].items():io.verified(loc/key,sha)
    with np.load(loc/'anchors.npz') as u:pts=u['points'];new=u['valid']
    with np.load(loc/'visibility.npz') as z:
        E=to(z['w2c']);K=to(z['K']);M=to(z['mesh']);G=to(z['gaussian'])
        O=-(E[:,:3,:3].transpose(1,2)@E[:,:3,3:4]).squeeze(-1)
    p=io.read(loc/'meta.json')['paths']
    banks={}
    for group in ('track','space','long'):
        names=[k for k in p if k.startswith(group+'/')]
        assert len(names)==26
        Q=torch.as_tensor([p[k] for k in names],dtype=torch.long,device='cuda')
        banks[group]=dict(K=K,E=E,O=O,M=M,G=G,Q=Q,names=names)
    return banks,new,pts,io.sha(root/'sealed.json')
def prior_anchors(n,c,X):
    loc=folder('R14')/'14A'/f'scan{n}'/f'cam{c}'
    with np.load(loc/'visibility.npz') as z:
        E=z['w2c'];K=z['K'];M=z['mesh'];G=z['gaussian']
    return np.stack([anchor_frame(X,dict(w2c=e,K=k),m,g) for e,k,m,g in zip(E,K,M,G)])
def retention(q,M):
    u,v=np.triu_indices(15,1)
    ref=M[0];ptr=q.cpu().numpy()
    a=M[ptr][:,:,ref]
    hits=[]
    for y in a:
        hits.append((y[u]&y[v]).sum(1))
    return int(ref.sum()),np.concatenate(hits)

