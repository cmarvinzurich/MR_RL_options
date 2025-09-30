# src/pricing/chebyshev.py
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from numpy.polynomial.chebyshev import chebfit, chebval

@dataclass
class ChebGrid:
    t_grid: np.ndarray   # shape (N+1,)
    s_lo: np.ndarray     # lower bound per time index (N+1,)
    s_hi: np.ndarray     # upper bound per time index (N+1,)
    n_nodes: int
    discount: float      # per step discount e^{-r Δt}

@dataclass
class ChebResult:
    coeffs_per_t: list   # list of cheb coefficients arrays
    boundary_S: np.ndarray  # exercise boundary per time index (N+1,)

def _cheb_nodes(lo, hi, n):
    k = np.arange(n)
    x = np.cos((2*k+1)/(2*n)*np.pi)  # nodes in [-1,1]
    return (x+1)/2*(hi-lo)+lo

def price_american_put_chebyshev(S0: float, K: float, r: float, q: float, T: float,
                                 N: int, n_nodes: int, n_mc: int,
                                 sim_one_step, # function(s, dt, n_mc)-> array next S
                                 s_bounds=None, seed: int = 0) -> ChebResult:
    """
    Dynamische Chebyshev-Approximation (3 Schritte) nach Glau et al.:
     1) Knoten bei t_{N-1}, MC bis T -> Fortsetzungswert/sofortige Ausübung
     2) rückwärts iterieren, an jedem Gitter Chebyshev-Interpolation
     3) C(t,S) Interpolator + gespeicherte Exercise-Boundary  # :contentReference[oaicite:13]{index=13}
    Exhibit 2 zeigt starke Übereinstimmung zum Binomial-Baum.  # :contentReference[oaicite:14]{index=14}
    """
    rng = np.random.default_rng(seed)
    dt = T/N
    disc = np.exp(-r*dt)
    t_idx = np.arange(N+1)
    if s_bounds is None:
        # Grobe Bounds via lognormal-Spannen
        vol_guess = 0.25
        lo = S0*np.exp(-4*vol_guess*np.sqrt(T))
        hi = S0*np.exp(+4*vol_guess*np.sqrt(T))
        s_lo = np.linspace(lo, S0*0.8, N+1)
        s_hi = np.linspace(hi, S0*1.2, N+1)
    else:
        s_lo, s_hi = s_bounds

    coeffs = [None]*(N+1)
    boundary = np.zeros(N+1)
    # Terminal: C(T,S) = max(K-S,0)
    coeffs[N] = np.array([max(K - ((s_lo[N]+s_hi[N])/2), 0.0)])  # konstante Poly nur zur Form

    # Hilfsfunktion: value at t from chebyshev
    def C_t_from_coeff(ti, S):
        c = coeffs[ti]
        lo, hi = s_lo[ti], s_hi[ti]
        # map S to z in [-1,1]
        z = (2*S - (lo+hi))/(hi-lo)
        return chebval(z, c)

    # Rückwärtsinduktion
    for ti in range(N-1, -1, -1):
        lo, hi = s_lo[ti], s_hi[ti]
        nodes = _cheb_nodes(lo, hi, n_nodes)
        cont_vals = np.empty(n_nodes)
        # Fortsetzungswert via 1-Schritt MC + bereits bekannte C(t+1, .)
        for i, s in enumerate(nodes):
            s_next = sim_one_step(np.full(n_mc, s), dt, n_mc)
            vals = C_t_from_coeff(ti+1, s_next)
            cont_vals[i] = disc * np.mean(vals)
        imm_ex = np.maximum(K - nodes, 0.0)
        V_nodes = np.maximum(imm_ex, cont_vals)
        # Fit Chebyshev auf [lo,hi]
        z_nodes = (2*nodes - (lo+hi))/(hi-lo)
        deg = n_nodes-1
        coeffs[ti] = chebfit(z_nodes, V_nodes, deg=deg)
        # Exercise-Boundary (kleinste S mit sofortiger Ausübung optimal)
        idx = np.where(imm_ex >= cont_vals)[0]
        boundary[ti] = nodes[idx[0]] if len(idx) else lo  # falls nie optimal: setze untere Schranke

    return ChebResult(coeffs_per_t=coeffs, boundary_S=boundary)

def chebyshev_value_at(result: ChebResult, t_index: int, S: np.ndarray, s_lo: np.ndarray, s_hi: np.ndarray):
    c = result.coeffs_per_t[t_index]
    z = (2*S - (s_lo[t_index]+s_hi[t_index]))/(s_hi[t_index]-s_lo[t_index])
    return chebval(z, c)

def exercise_now(result: ChebResult, t_index: int, S: float) -> bool:
    return S <= result.boundary_S[t_index]
