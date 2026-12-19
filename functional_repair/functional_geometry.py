"""Deployment-aware rank-constrained functional repair, NumPy implementation.

Rows x are augmented/normalized features. Each record is one context:
x: (tokens, d_in), g: (tokens, d_out), e: (tokens,d_out), 
f: (score draws,tokens,d_out). g = gradient of mean prediction KL;
f = score gradient of sum of independent sampled log probabilities / sqrt(m).
"""
import numpy as np
from scipy.linalg import eigh, svd

def invsqrt(a, damp):
    a=(a+a.T)*.5
    rho=max(float(np.trace(a)/len(a))*damp,1e-12)
    s,u=eigh(a,check_finite=False)
    return (u*(np.maximum(s,0)+rho)**(-.5))@u.T, rho

def moments(records):
    d=records[0]["x"].shape[1]; h=records[0]["g"].shape[1]
    C=np.zeros((d,d),np.float64); B=np.zeros((d,h),np.float64)
    F=np.zeros((h,h),np.float64); M=np.zeros((h,h),np.float64)
    S=np.zeros((d,h),np.float64); n=0
    for r in records:
        x,g,e,f=r["x"],r["g"],r["e"],r["f"]
        # Float32 products are accumulated into FP64 matrices across contexts.
        C+=x.T@x; B+=x.T@g; M+=e.T@g; S+=x.T@e
        F+=sum(z.T@z for z in f)/len(f)
        n+=len(x)
    return C/n,B/len(records),F/len(records),(M+M.T)/(2*len(records)),S/n

def factorize(C,B,F,k,damp_x,damp_f,use_fisher=True):
    A,dx=invsqrt(C,damp_x)
    if use_fisher: Z,df=invsqrt(F,damp_f)
    else: Z=np.eye(F.shape[0]);df=0.
    L,s,R=svd(A@B@Z,full_matrices=False,check_finite=False,lapack_driver="gesdd")
    V=A@L[:,:k]; U=Z@R[:k].T
    K=-np.diag(s[:k])
    # Exact gain in the damped, separable quadratic only; useful for rank
    # budget diagnostics. Not a prediction of actual accuracy or nonlinear KL.
    total=float(.5*np.sum(s*s))
    gains={str(j):float(.5*np.sum(s[:j]**2)) for j in sorted(set(
           [min(i,len(s)) for i in (1,2,4,8,16,32,64,k)]))}
    return V,U,K,dict(damp_x=dx,damp_f=df,singular_values=s[:k].tolist(),
                      separable_total_predicted_gain=total,
                      separable_rank_predicted_gain=gains,
                      rank_gain_fraction=(gains[str(k)]/total if total>0 else 0.))

def signed_ridge(C,M,S,k,ridge):
    # Same all-token calibration, SSR direction + regression in shared features.
    eig,U=eigh(M,subset_by_index=[len(M)-k,len(M)-1],check_finite=False)
    U=U[:,::-1]; eig=eig[::-1]
    reg=max(float(np.trace(C)/len(C))*ridge,1e-12)
    V=np.linalg.solve(C+reg*np.eye(len(C)),-S@U)
    return V,U,np.eye(k),dict(signed_eigenvalues=eig.tolist(),ridge=reg)

def reduced_moments(records,V,U):
    """Context-aggregate vs token-diagonal score outer products in rank^2."""
    k=V.shape[1]; n=k*k
    ell=np.zeros(n); Hjoint=np.zeros((n,n)); Htoken=np.zeros((n,n))
    for r in records:
        a=r["x"]@V; c=r["g"]@U
        ell+=(a.T@c).reshape(-1)
        for score in r["f"]:
            b=score@U
            q=(a.T@b).reshape(-1)
            Hjoint+=np.outer(q,q)/len(r["f"])
            qt=(a[:,:,None]*b[:,None,:]).reshape(-1,n)
            Htoken+=(qt.T@qt)/len(r["f"])
    m=len(records)
    return ell/m,Hjoint/m,Htoken/m

def shrink(H,eta):
    # V,U are whitened by damped separable factors, giving an identity prior.
    return (1-eta)*(H+H.T)*.5+eta*np.eye(len(H))

def solve_reduced(ell,H,eta):
    return -np.linalg.solve(shrink(H,eta),ell)

def quad(ell,H,q):
    return float(ell@q+.5*q@H@q)

def constrained(ell,H,ell_protect,H_protect,eta,tol=0.0):
    """Convex quadratic no-increase constraint in the shared rank-k subspace.

    Uses regularized/shrunk PSD surrogates for both objectives. 0 feasible.
    Dual stationarity solution for multiplier lambda; bisection until feasible.
    Conservative fallback to zero if numerical feasibility cannot be found.
    """
    A=shrink(H,eta); D=shrink(H_protect,eta)
    def q(lam):
        return -np.linalg.solve(A+lam*D,ell+lam*ell_protect)
    def constraint(v): return quad(ell_protect,D,v)
    v0=q(0)
    if constraint(v0)<=tol:
        return v0,0.,constraint(v0)
    lo=0.;hi=1.
    for _ in range(40):
        if constraint(q(hi))<=tol:break
        hi*=2
    else:
        z=np.zeros_like(v0)
        return z,float("inf"),constraint(z)
    for _ in range(42):
        mid=(lo+hi)/2
        if constraint(q(mid))<=tol:hi=mid
        else:lo=mid
    v=q(hi)
    return v,hi,constraint(v)

def to_adapter(V,U,K,mean,scale):
    # (x-mean)/scale, plus homogeneous bias feature of 1.
    A=V@K
    return dict(w=(A[:-1]/scale).astype(np.float32),mean=mean.astype(np.float32),
                bias=A[-1].astype(np.float32),u=U.astype(np.float32))

def selftest():
    rng=np.random.default_rng(42)
    C=np.diag([4.,2.,1.]);F=np.diag([9.,4.,1.])
    B=rng.normal(size=(3,3))
    V,U,K,_=factorize(C,B,F,3,1e-8,1e-8)
    w=V@K@U.T
    assert np.max(np.abs(w+np.linalg.solve(C,B)@np.linalg.inv(F)))<1e-6
    V,U,K,_=factorize(C,B,F,1,1e-8,1e-8)
    assert np.linalg.matrix_rank(V@K@U.T,tol=1e-8)==1
    records=[dict(x=np.array([[1.,0.],[1.,0.]]),
                  g=np.array([[1.,0.],[1.,0.]]),e=np.zeros((2,2)),
                  f=np.array([[[1.,0.],[1.,0.]]]))]
    ell,Hj,Ht=reduced_moments(records,np.eye(2),np.eye(2))
    assert Hj[0,0]==4 and Ht[0,0]==2 and ell[0]==2
    z,lam,ql=constrained(np.array([-1.,0.]),np.eye(2),
                         np.array([1.,0.]),np.eye(2),.2)
    assert ql<=1e-9 and lam>0 and abs(z[0])<1e-7
    print("functional repair synthetic tests passed")
if __name__=="__main__": selftest()
