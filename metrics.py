# src/eval/metrics.py
from __future__ import annotations
import torch
import numpy as np

def rsqp(xi: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Root Semi-Quadratic Penalty (RSQP):
        rho_RSQR = sqrt( E[ xi^2 * 1{xi>0} ] )
    Konform zu Gl. (2); in der MCPG-Optimierung wird der Gradient von RSQP verwendet,
    und die Belohnung am Ende einer Episode ist r_T = -RSQP (s. Eq. (10)).  # :contentReference[oaicite:5]{index=5}
    """
    pos = torch.clamp(xi, min=0.0)
    return torch.sqrt(torch.mean(pos.pow(2)) + eps)

def hedging_error_short(payoff: torch.Tensor, V_T: torch.Tensor) -> torch.Tensor:
    """
    Hedging-Fehler bei Short-Position: xi_T = Ψ(S_T) - V_T^delta  # :contentReference[oaicite:6]{index=6}
    """
    return payoff - V_T

def pnl_histogram(samples: np.ndarray, bins: int = 50):
    hist, edges = np.histogram(samples, bins=bins)
    return hist, edges
