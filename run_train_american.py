# run_train_american.py
import numpy as np, torch
from src.envs.american_env import AmericanConfig, AmericanPutHedgingEnv
from src.market.gjr_garch import GJRGARCHParams, simulate_paths
from src.pricing.chebyshev import price_american_put_chebyshev
from src.models.policy import PolicyNet
from src.algos.mcpg import mcpg_train, TrainConfig

def gbm_one_step(s_now: np.ndarray, dt: float, n_mc: int, mu: float=0.0, sigma: float=0.2, rng=None):
    if rng is None: rng = np.random.default_rng()
    z = rng.standard_normal((n_mc, s_now.shape[0]))
    s_next = s_now[None,:] * np.exp((mu-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*z)
    return s_next.mean(axis=0)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T = 63; S0=100.0; K=100.0; r=q=0.0; kappa=0.005
    acfg = AmericanConfig(T_steps=T, r=r, q=q, kappa=kappa, S0=S0, K=K, pos_clip=1.5)

   
    N=T; n_nodes=17; n_mc=2000
    rng = np.random.default_rng(123)
    cheb_res = price_american_put_chebyshev(S0, K, r, q, T/252, N, n_nodes, n_mc,
                                            sim_one_step=lambda s,dt,mc: gbm_one_step(s, dt, mc, sigma=0.2, rng=rng),
                                            seed=123)
    # Bounds aus der Price-Engine ableiten (hier heuristisch identisch zur internen Wahl)
    vol_guess=0.25; lo=S0*np.exp(-4*vol_guess*np.sqrt(T/252)); hi=S0*np.exp(+4*vol_guess*np.sqrt(T/252))
    s_lo = np.linspace(lo, S0*0.8, N+1); s_hi = np.linspace(hi, S0*1.2, N+1)

  
    params = GJRGARCHParams(mu=0.0, nu0=1e-5, nu=0.05, lam=0.1, xi=0.9)

    def make_env():
        S_path, _ = simulate_paths(params, S0, T, 1, rng)
        return AmericanPutHedgingEnv(acfg, S_path[0], cheb_res, s_lo, s_hi, device=device)

    def make_val_env():
        S_path, _ = simulate_paths(params, S0, T, 1, rng)
        return AmericanPutHedgingEnv(acfg, S_path[0], cheb_res, s_lo, s_hi, device=device)

    policy = PolicyNet(state_dim=3, hidden=128, depth=3, pos_clip=acfg.pos_clip)
    tcfg = TrainConfig(batch_episodes=512, max_updates=200, lr=1e-4, val_every=10, patience=20, device=device, seed=43)
    policy, best_val = mcpg_train(make_env, policy, tcfg, make_val_env)
    print(f"[American] Best Val RSQP: {best_val:.6f}")

if __name__ == "__main__":
    main()
