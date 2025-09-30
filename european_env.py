# src/envs/european_env.py
from __future__ import annotations
import numpy as np
import torch
from dataclasses import dataclass

@dataclass
class EuropeanConfig:
    T_steps: int = 63
    r: float = 0.0
    q: float = 0.0
    kappa: float = 0.0      # proportional TC
    S0: float = 100.0
    K: float = 100.0
    sigma_pricing: float = 0.2   # nur für initialen Preis (Cash)
    pos_clip: float = 1.5        # |delta| limit pro Nominal

class EuropeanHedgingEnv:
    """
    Gym-ähnliche Umgebung mit Zustand s_t = [t/T, S_t/S0, V_t/V0, IV_level_t, IV_slope_t],
    Aktion a_t = δ_{t+1} ∈ R (kontinuierlich), Self-Financing mit Kosten gem. Gl. (1),
    Reward nur am Ende: -RSQP(ξ_T).  # :contentReference[oaicite:15]{index=15}
    """
    def __init__(self, cfg: EuropeanConfig, S_path: np.ndarray,
                 iv_level: np.ndarray, iv_slope: np.ndarray, device="cpu"):
        assert len(S_path) == cfg.T_steps+1
        self.cfg = cfg
        self.device = device
        self.S_path = torch.tensor(S_path, dtype=torch.float32, device=device)
        self.iv_level = torch.tensor(iv_level, dtype=torch.float32, device=device)
        self.iv_slope = torch.tensor(iv_slope, dtype=torch.float32, device=device)
        self.dt = 1.0/252.0
        # Initiale Cash-Position = Optionpreis (Short-Position -> Cashzufluss)
        from ..baselines.delta import bs_call_price
        V0 = bs_call_price(cfg.S0, cfg.K, cfg.r, cfg.q, cfg.sigma_pricing, self.dt*cfg.T_steps)
        self.V0 = float(V0)
        self.reset()

    def reset(self):
        self.t = 0
        self.delta_t = torch.tensor(0.0, device=self.device)  # δ_0
        self.cash_t = torch.tensor(self.V0, device=self.device)  # φ_0 = Premium
        self.value_t = self.cash_t + self.delta_t * self.S_path[0]
        return self._state()

    def _state(self):
        cfg = self.cfg
        t_norm = self.t / cfg.T_steps
        S_norm = (self.S_path[self.t] / cfg.S0)
        V_norm = (self.value_t / self.V0)
        return torch.stack([
            torch.tensor(t_norm, device=self.device),
            S_norm,
            V_norm,
            self.iv_level[self.t],
            self.iv_slope[self.t]
        ], dim=0)

    def step(self, action_next_delta: torch.Tensor):
        cfg = self.cfg
        S_t = self.S_path[self.t]
        # Clip Positionsband
        action = torch.clamp(action_next_delta, -cfg.pos_clip, cfg.pos_clip)
        # Self-Financing (diskret), exakt wie Gl. (1).  # :contentReference[oaicite:16]{index=16}
        phi_next = (self.cash_t * torch.exp(torch.tensor(cfg.r*self.dt, device=self.device))
                   + self.delta_t * S_t * torch.exp(torch.tensor(cfg.q*self.dt, device=self.device))
                   - cfg.kappa * S_t * torch.abs(action - self.delta_t))
        self.delta_t = action
        self.cash_t = phi_next
        # Rebalance am Periodenende → nächster Preis
        self.t += 1
        S_next = self.S_path[self.t]
        self.value_t = self.cash_t + self.delta_t * S_next
        done = (self.t == cfg.T_steps)
        reward = torch.tensor(0.0, device=self.device)
        if done:
            # Terminaler Payoff (Call)
            payoff = torch.clamp(S_next - self.cfg.K, min=0.0)
            xi_T = payoff - self.value_t  # Short-Hedger  # :contentReference[oaicite:17]{index=17}
            from ..eval.metrics import rsqp
            reward = -rsqp(xi_T.unsqueeze(0))
        return self._state(), reward, done, {}
