"""Discrete HMM (numpy, batched EM with scaling). Events only."""
import numpy as np
def pad(df):
    g=df.groupby("sequence_id",sort=False).event_id.apply(lambda s:s.values.astype(int))
    L=np.array([len(x) for x in g]); X=np.full((len(g),L.max()),-1)
    for i,x in enumerate(g): X[i,:len(x)]=x
    return X,L,list(g.index)
def fit(X,L,S=16,iters=40,seed=0,V=14,verbose=True):
    rng=np.random.default_rng(seed); N,T=X.shape
    pi=np.full(S,1/S); A=rng.dirichlet(np.ones(S)*5,S)*0.5+np.eye(S)*0.5; A/=A.sum(1,keepdims=True)
    B=rng.dirichlet(np.ones(V),S)
    M=(X>=0); Xc=np.where(M,X,0)
    for it in range(iters):
        al=np.zeros((T,N,S)); c=np.ones((T,N))
        a=pi*B[:,Xc[:,0]].T; c[0]=a.sum(1); al[0]=a/c[0][:,None]
        for t in range(1,T):
            a=(al[t-1]@A)*B[:,Xc[:,t]].T; m=M[:,t]
            s=a.sum(1); s=np.where(m,s,1.0); a=np.where(m[:,None],a/s[:,None],al[t-1]); c[t]=s; al[t]=a
        ll=np.log(c).sum()
        be=np.ones((N,S)); An=np.zeros((S,S)); Bn=np.zeros((S,V)); pin=np.zeros(S)
        for t in range(T-1,-1,-1):
            m=M[:,t]
            g=al[t]*be; g/=g.sum(1,keepdims=True); g=g*m[:,None]
            np.add.at(Bn.T,Xc[:,t],g)  # Bn[:,v]+=g
            if t==0: pin=g.sum(0)
            if t>0:
                mt=M[:,t]
                eb=B[:,Xc[:,t]].T*be/c[t][:,None]   # N,S
                xi=al[t-1][:,:,None]*A[None]*eb[:,None,:]
                An+= (xi*mt[:,None,None]).sum(0)
                nb=(eb@A.T); be=np.where(mt[:,None],nb,be)
        A=An/An.sum(1,keepdims=True); B=(Bn+1e-3)/(Bn+1e-3).sum(1,keepdims=True); pi=(pin+1e-3)/(pin+1e-3).sum()
        if verbose: print(f"  iter {it} loglik/event {ll/M.sum():.4f}",flush=True)
    return pi,A,B
def predictive(X,pi,A,B):
    """returns array (N,T,V): p(x_{t+1} | x_0..x_t) and filtered states (N,T,S)"""
    N,T=X.shape; S=len(pi); M=X>=0; Xc=np.where(M,X,0)
    out=np.zeros((N,T,B.shape[1]),np.float32); st=np.zeros((N,T,S),np.float32)
    a=pi*B[:,Xc[:,0]].T; a/=a.sum(1,keepdims=True)
    for t in range(T):
        if t>0:
            a=(a@A)*B[:,Xc[:,t]].T; a/=a.sum(1,keepdims=True)
        st[:,t]=a; out[:,t]=(a@A)@B
    return out,st
