# src/market/iv_features.py
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class AR1Params:
    phi: float
    mu: float
    sigma: float

def fit_ar1(x: np.ndarray) -> AR1Params:
    """
    Schätzt x_t = mu*(1-phi) + phi x_{t-1} + eps_t, eps~N(0, sigma^2).
    """
    x = np.asarray(x)
    x_lag = x[:-1]
    y = x[1:]
    A = np.vstack([x_lag, np.ones_like(x_lag)]).T
    phi, c = np.linalg.lstsq(A, y, rcond=None)[0]
    mu = c / (1 - phi)
    resid = y - (phi*x_lag + c)
    sigma = float(np.sqrt(np.mean(resid**2)))
    return AR1Params(phi=float(phi), mu=float(mu), sigma=sigma)

def simulate_ar1(params: AR1Params, x0: float, n_steps: int, rng: np.random.Generator):
    x = np.empty(n_steps)
    x_prev = x0
    for t in range(n_steps):
        eps = rng.normal(0.0, params.sigma)
        x[t] = params.mu*(1-params.phi) + params.phi*x_prev + eps
        x_prev = x[t]
    return x

def generate_iv_level_and_slope(n_steps: int, rng: np.random.Generator,
                                level_params: AR1Params = AR1Params(0.98, 0.20, 0.01),
                                slope_params: AR1Params = AR1Params(0.95, 0.00, 0.01)):
    """
    Einfacher IV-Level (z.B. ATM-IV) und Smile-Slope als AR(1)-Signale.
    Diese dienen nur als Zustandssignale, nicht als Pricer; empirischer Nutzen mit
    Transaktionskosten ist dokumentiert.  # :contentReference[oaicite:12]{index=12}
    """
    level = simulate_ar1(level_params, level_params.mu, n_steps, rng)
    slope = simulate_ar1(slope_params, slope_params.mu, n_steps, rng)
    return level, slope
