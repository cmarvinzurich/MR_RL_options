# run_train_european.py
import numpy as np, torch
from src.envs.european_env import EuropeanConfig, EuropeanHedgingEnv
from src.market.gjr_garch import GJRGARCHParams, simulate_paths
from src.market.iv_features import generate_iv_level_and_slope
from src.models.policy import PolicyNet
from src.algos.mcpg import mcpg_train, TrainConfig

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T = 63; S0=100.0; K=100.0; r=q=0.0; kappa=0.005  # 0.5% Transaktionskosten
    cfg = EuropeanConfig(T_steps=T, r=r, q=q, kappa=kappa, S0=S0, K=K, sigma_pricing=0.2, pos_clip=1.5)
    # Für Demo: simple GJR-Parameter (bitte real kalibrieren, s. gjr_garch.fit)  # :contentReference[oaicite:22]{index=22}
    params = GJRGARCHParams(mu=0.0, nu0=1e-5, nu=0.05, lam=0.1, xi=0.9)
    rng = np.random.default_rng(123)
    def make_env():
        S_path, _ = simulate_paths(params, S0, T, 1, rng)
        iv_level, iv_slope = generate_iv_level_and_slope(T+1, rng)
        return EuropeanHedgingEnv(cfg, S_path[0], iv_level, iv_slope, device=device)

    def make_val_env():
        S_path, _ = simulate_paths(params, S0, T, 1, rng)
        iv_level, iv_slope = generate_iv_level_and_slope(T+1, rng)
        return EuropeanHedgingEnv(cfg, S_path[0], iv_level, iv_slope, device=device)

    policy = PolicyNet(state_dim=5, hidden=128, depth=3, pos_clip=cfg.pos_clip)
    tcfg = TrainConfig(batch_episodes=512, max_updates=200, lr=1e-4, val_every=10, patience=20, device=device, seed=42)
    policy, best_val = mcpg_train(make_env, policy, tcfg, make_val_env)
    print(f"[European] Best Val RSQP: {best_val:.6f}")

if __name__ == "__main__":
    main()
