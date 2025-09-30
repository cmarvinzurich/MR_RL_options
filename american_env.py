# src/envs/american_env.py
from __future__ import annotations
import numpy as np
import torch
from dataclasses import dataclass
from ..pricing.chebyshev import ChebResult, chebyshev_value_at, exercise_now

@dataclass
class AmericanConfig:
    T_steps: int = 63
    r: float = 0.0
    q: float = 0.0
    kappa: float = 0.0
    S0: float = 100.0
    K: float = 100.0
    pos_clip: float = 1.5

class AmericanPutHedgingEnv:
    """
    Zustand s_t = [t/T, S_t/S0, V_t/V0] (+ optional IV-Features analog).
    Episode endet bei exogener Exercise-Rule aus Chebyshev-Boundary oder bei T.
    Reward am Ende: -RSQP(ξ_τ).  # :contentReference[oaicite:18]{index=18}
    """
    def __init__(self, cfg: AmericanConfig, S_path: np.ndarray, cheb: ChebResult,
                 s_lo: np.ndarray, s_hi: np.ndarray, device="cpu"):
        assert len(S_path) == cfg.T_steps+1
        self.cfg = cfg
        self.device = device
        self.S_path = torch.tensor(S_path, dtype=torch.float32, device=device)
        self.cheb = cheb
        self.s_lo = s_lo
        self.s_hi = s_hi
        self.dt = 1.0/252.0
        # Start-Cash = Preis des amerikanischen Puts aus Chebyshev an t=0
        C0 = chebyshev_value_at(cheb, 0, np.array([cfg.S0]), s_lo, s_hi)[0]
        self.V0 = float(C0)
        self.reset()

    def reset(self):
        self.t = 0
        self.delta_t = torch.tensor(0.0, device=self.device)
        self.cash_t = torch.tensor(self.V0, device=self.device)
        self.value_t = self.cash_t + self.delta_t * self.S_path[0]
        self.done = False
        return self._state()

    def _state(self):
        t_norm = self.t / self.cfg.T_steps
        S_norm = self.S_path[self.t] / self.cfg.S0
        V_norm = self.value_t / self.V0
        return torch.stack([torch.tensor(t_norm, device=self.device), S_norm, V_norm], dim=0)

    def step(self, action_next_delta: torch.Tensor):
        if self.done:
            raise RuntimeError("Episode already done.")
        cfg = self.cfg
        S_t = self.S_path[self.t]
        action = torch.clamp(action_next_delta, -cfg.pos_clip, cfg.pos_clip)
        phi_next = (self.cash_t * torch.exp(torch.tensor(cfg.r*self.dt, device=self.device))
                   + self.delta_t * S_t * torch.exp(torch.tensor(cfg.q*self.dt, device=self.device))
                   - cfg.kappa * S_t * torch.abs(action - self.delta_t))
        self.delta_t = action
        self.cash_t = phi_next
        self.t += 1
        S_next = self.S_path[self.t]
        self.value_t = self.cash_t + self.delta_t * S_next
        # Early exercise?
        ex_now = exercise_now(self.cheb, self.t, float(S_next))
        done = ex_now or (self.t == cfg.T_steps)
        reward = torch.tensor(0.0, device=self.device)
        if done:
            self.done = True
            # Terminaler Wert: bei Übung -> Auszahlung (K-S)^+, sonst am T (K-S_T)^+
            payoff = torch.clamp(cfg.K - S_next, min=0.0)
            xi_tau = payoff - self.value_t
            from ..eval.metrics import rsqp
            reward = -rsqp(xi_tau.unsqueeze(0))
        return self._state(), reward, done, {}
