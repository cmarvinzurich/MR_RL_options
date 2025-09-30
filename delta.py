# src/baselines/delta.py
from __future__ import annotations
import numpy as np
from scipy.stats import norm

def _d1(S, K, r, q, sigma, tau):
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))

def bs_call_price(S, K, r, q, sigma, tau):
    """Black-Scholes Call (Benchmark). Appendix A.  # :contentReference[oaicite:7]{index=7}"""
    d1 = _d1(S, K, r, q, sigma, tau)
    d2 = d1 - sigma * np.sqrt(tau)
    return S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)

def bs_delta_call(S, K, r, q, sigma, tau):
    """Black-Scholes-Delta (Call). Appendix A.  # :contentReference[oaicite:8]{index=8}"""
    d1 = _d1(S, K, r, q, sigma, tau)
    return np.exp(-q * tau) * norm.cdf(d1)

def leland_effective_sigma(sigma, kappa, rebalance_per_year):
    """
    Leland (1985) effektive Volatilität (Appendix A, Gl. für \u007F\sigma~^2):
      sigma_tilde^2 = sigma^2 * ( 1 + sqrt(2/pi) * 2*kappa / (sigma*sqrt(lambda)) )
    wobei lambda die Rebalancing-Frequenz pro Jahr ist.
    Quelle: Appendix A, S. 37 des IV-Surface-Papers.  # :contentReference[oaicite:9]{index=9}
    """
    lam = float(rebalance_per_year)
    adj = np.sqrt(2/np.pi) * (2.0 * kappa) / (sigma * np.sqrt(lam))
    return sigma * np.sqrt(1.0 + adj)

def leland_delta_call(S, K, r, q, sigma, tau, kappa, rebalance_per_year):
    """
    Leland-Delta: wie Black-Scholes, aber mit sigma_tilde (Appendix A).  # :contentReference[oaicite:10]{index=10}
    """
    sigma_tilde = leland_effective_sigma(sigma, kappa, rebalance_per_year)
    return bs_delta_call(S, K, r, q, sigma_tilde, tau)
