"""Algebraically equivalent top-subspace metric using sample Gram eigensystems."""
import numpy as np
from scipy.linalg import eigh
import torch

def score_metrics(x,y,original):
    x=x.float();y=y.float()
    nmse=((x-y).square().sum()/x.square().sum().clamp_min(1e-12)).item()
    a=x-x.mean(0);b=y-y.mean(0)
    ka=a@a.T;kb=b@b.T
    cka=((ka*kb).sum()/(ka.norm()*kb.norm()).clamp_min(1e-12)).item()
    d=torch.cdist(x,x).square()
    bw=d[d>0].median().clamp_min(1e-8) if (d>0).any() else torch.tensor(1.)
    mmd=(torch.exp(-d/bw).mean()+torch.exp(-torch.cdist(y,y).square()/bw).mean()-2*torch.exp(-torch.cdist(x,y).square()/bw).mean()).item()
    k=min(32,len(x)-1,x.shape[1])
    if k<=0:return original(x,y)
    # Leading right singular directions from a centered sample Gram matrix.
    # Only k vectors of n x n are required, rather than full SVD of n x d.
    def right_basis(z,gram):
        s,u=eigh(gram.double().numpy(),subset_by_index=[len(z)-k,len(z)-1],check_finite=False)
        if s[0]<=max(float(s[-1])*1e-6,1e-10):return None
        v=(torch.from_numpy(u).float().T@z)/torch.from_numpy(s).float().sqrt()[:,None]
        return torch.linalg.qr(v.T,mode="reduced").Q
    u=right_basis(a,ka);v=right_basis(b,kb)
    if u is None or v is None:return original(x,y)
    sv=torch.linalg.svdvals(u.T@v).clamp(0,1)
    angle=(1-sv.square()).mean().sqrt().item()
    return dict(nmse=nmse,one_minus_cka=1-cka,mmd2_biased=mmd,principal_angle_distance=angle)

def check_equivalence(original):
    gen=torch.Generator().manual_seed(17)
    x=torch.randn(80,128,generator=gen);y=x+.2*torch.randn(80,128,generator=gen)
    a=original(x,y);b=score_metrics(x,y,original)
    assert all(abs(a[k]-b[k])<2e-4 for k in a), (a,b)
    print("Gram/SVD shift metric equivalence: synthetic check passed",flush=True)
