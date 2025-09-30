# src/market/gjr_garch.py
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from arch.univariate import ConstantMean, GARCH, Normal

@dataclass
class GJRGARCHParams:
    mu: float
    nu0: float
    nu: float
    lam: float
    xi: float

def fit_gjr_garch(log_returns: pd.Series) -> GJRGARCHParams:
    """
    MLE-Fit für GJR-GARCH(1,1) Logreturns Y_t:
      Y_t = mu + eps_t,   eps_t = sigma_t z_t,
      sigma_t^2 = nu0 + (nu + lam * I_{t-1}) eps_{t-1}^2 + xi * sigma_{t-1}^2
    (Hebeleffekt).  # :contentReference[oaicite:11]{index=11}
    """
    y = log_returns.values
    am = ConstantMean(y)
    am.volatility = GARCH(p=1, o=1, q=1)
    am.distribution = Normal()
    res = am.fit(disp="off")
    mu = res.params["mu"]
    # arch Parameter: omega, alpha[1], gamma[1] (asym.), beta[1]
    nu0 = res.params["omega"]
    nu = res.params["alpha[1]"]
    lam = res.params["gamma[1]"]
    xi = res.params["beta[1]"]
    return GJRGARCHParams(mu=mu, nu0=nu0, nu=nu, lam=lam, xi=xi)

def simulate_paths(params: GJRGARCHParams, S0: float, n_steps: int, n_paths: int, rng: np.random.Generator, r: float = 0.0):
    """
    Simuliert Preise S_t = S_{t-1} * exp(Y_t), tägliche Schritte (Δ=1/252).
    """
    mu, nu0, nu, lam, xi = params.mu, params.nu0, params.nu, params.lam, params.xi
    Y = np.zeros((n_paths, n_steps), dtype=float)
    sig2 = np.full((n_paths,), nu0/(1 - nu - xi - lam/2 + 1e-12))
    z = rng.standard_normal((n_paths, n_steps))
    for t in range(n_steps):
        eps = np.sqrt(sig2) * z[:, t]
        Y[:, t] = mu + eps
        I = (Y[:, t-1] - mu < 0) if t > 0 else np.zeros(n_paths, dtype=bool)
        sig2 = nu0 + (nu + lam*I)*eps**2 + xi*sig2
    # Preise
    S = np.empty((n_paths, n_steps+1))
    S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum(Y, axis=1))
    return S, Y
