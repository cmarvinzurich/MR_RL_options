# tests/test_chebyshev.py
import numpy as np
from src.pricing.chebyshev import price_american_put_chebyshev, chebyshev_value_at
from math import exp, sqrt

def gbm_one_step(s_now, dt, n_mc, mu=0.0, sigma=0.2, rng=None):
    if rng is None: rng = np.random.default_rng(1)
    z = rng.standard_normal((n_mc, s_now.shape[0]))
    s_next = s_now[None,:] * np.exp((mu-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*z)
    return s_next.mean(axis=0)

def binomial_american_put_boundary(S0,K,r,q,sigma,T,N):
    # Einfacher CRR-Baum für Boundary (nur zu Testzwecken)
    dt=T/N; u=exp(sigma*sqrt(dt)); d=1/u; p=(exp((r-q)*dt)-d)/(u-d)
    # Backward boundary als kleinstes S, bei dem Ausübung optimal
    S_levels=[S0*(u**j)*(d**(N-j)) for j in range(N+1)]
    # Preisbaum
    V=[max(K-s,0.0) for s in S_levels]
    boundary=np.zeros(N+1); boundary[N]=K  # grob
    for t in range(N-1, -1, -1):
        newV=[]
        for j in range(t+1):
            S=S0*(u**j)*(d**(t-j))
            hold=exp(-r*dt)*(p*V[j+1] + (1-p)*V[j])
            ex=max(K-S,0.0)
            newV.append(max(ex,hold))
        V=newV
        # Boundary als numerischer Schätzer: min S mit ex>=hold
        bs=[]
        for j in range(t+1):
            S=S0*(u**j)*(d**(t-j))
            hold=exp(-r*dt)*(p*V[j+1] + (1-p)*V[j]) if j+1<len(V) else V[j]
            ex=max(K-S,0.0)
            if ex>=hold: bs.append(S)
        boundary[t]=min(bs) if bs else S0*(d**t)
    return boundary

def test_chebyshev_boundary_vs_binomial():
    S0=100; K=100; r=q=0.0; sigma=0.2; T=1.0; N=25
    res = price_american_put_chebyshev(S0,K,r,q,T,N,n_nodes=17,n_mc=5000,
                                       sim_one_step=lambda s,dt,mc: gbm_one_step(s, dt, mc, sigma=sigma))
    # heuristische Bounds wie in Engine
    vol_guess=0.25; lo=S0*np.exp(-4*vol_guess*np.sqrt(T)); hi=S0*np.exp(+4*vol_guess*np.sqrt(T))
    s_lo=np.linspace(lo, S0*0.8, N+1); s_hi=np.linspace(hi, S0*1.2, N+1)
    # Binomial-Referenz
    ref = binomial_american_put_boundary(S0,K,r,q,sigma,T,N)
    # relative Abweichung über die Zeit < 1%
    rel_err = np.max(np.abs(res.boundary_S - ref)/np.maximum(ref,1e-8))
    assert rel_err < 0.01
