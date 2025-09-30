# src/algos/mcpg.py
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from tqdm import trange
from ..eval.metrics import rsqp

@dataclass
class TrainConfig:
    batch_episodes: int = 1024
    max_updates: int = 5000
    lr: float = 1e-4
    grad_clip: float = 1.0
    val_every: int = 50
    patience: int = 20
    device: str = "cpu"
    seed: int = 123

def set_global_seed(seed: int):
    import random, os
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def mcpg_train(make_env_fn, policy: nn.Module, cfg: TrainConfig, make_val_env_fn=None):
    """
    MCPG-Update:
        theta <- theta - alpha * grad_theta RSQP( {xi_T^(n)}_{n=1}^N )   (Gl. 8)  # :contentReference[oaicite:19]{index=19}
    - Pfade sind exogen; Gradienten fließen durch die Aktionen delta_{t+1}.
    - Reward nur am Ende (Sparse-Reward).  # :contentReference[oaicite:20]{index=20}
    """
    set_global_seed(cfg.seed)
    policy.to(cfg.device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    best_val = float("inf"); best_state = None; stale=0
    for upd in trange(cfg.max_updates, desc="MCPG"):
        # --- Simuliere batch Episoden ---
        xi_terms = []
        for _ in range(cfg.batch_episodes):
            env = make_env_fn()
            s = env.reset()
            done = False
            while not done:
                a = policy(s.unsqueeze(0)).squeeze(0)
                s, r, done, _ = env.step(a)
            # r = -RSQP(xi): hole xi aus r rückwärts (wir berechnen RSQP aus xi direkt, konsistent)
            # Da r = -RSQP und RSQP = sqrt(E[...]): wir sammeln hier den xi, RSQP später auf Batch.
            # Um xi zu bekommen, berechnen wir r nicht direkt sondern replizieren Endschritt:
            # -> env.value_t und payoff liegen beim Done-Transition bereits vor.
            # In unseren Envs speichert step bereits reward=-RSQP(xi); wir benötigen xi:
            # Daher berechnen wir xi erneut deterministisch:
            if hasattr(env, "cfg") and hasattr(env, "S_path"):
                S_next = env.S_path[env.t]
                if hasattr(env.cfg, "K"):
                    if env.__class__.__name__.startswith("European"):
                        payoff = torch.clamp(S_next - env.cfg.K, min=0.0)
                    else:
                        payoff = torch.clamp(env.cfg.K - S_next, min=0.0)
                    xi = payoff - env.value_t
                    xi_terms.append(xi)
                else:
                    raise RuntimeError("Environment missing K.")
            else:
                raise RuntimeError("Environment missing required attributes.")

        xis = torch.stack(xi_terms).to(cfg.device)
        loss = rsqp(xis)   # minimieren
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        opt.step()

        # --- Validierung ---
        if make_val_env_fn and (upd % cfg.val_every == 0):
            with torch.no_grad():
                xi_val = []
                for _ in range(max(64, cfg.batch_episodes//8)):
                    env = make_val_env_fn()
                    s = env.reset(); done=False
                    while not done:
                        a = policy(s.unsqueeze(0)).squeeze(0)
                        s, r, done, _ = env.step(a)
                    S_next = env.S_path[env.t]
                    if env.__class__.__name__.startswith("European"):
                        payoff = torch.clamp(S_next - env.cfg.K, min=0.0)
                    else:
                        payoff = torch.clamp(env.cfg.K - S_next, min=0.0)
                    xi_val.append(payoff - env.value_t)
                val_metric = rsqp(torch.stack(xi_val))
            if val_metric.item() + 1e-9 < best_val:
                best_val = float(val_metric.item())
                best_state = {k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= cfg.patience:
                # Early stopping (wie in Studie, nur MCPG stoppte früh).  # :contentReference[oaicite:21]{index=21}
                break

    if best_state is not None:
        policy.load_state_dict(best_state)
    return policy, best_val
