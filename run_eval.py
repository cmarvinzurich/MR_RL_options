# run_eval.py
import numpy as np
from src.baselines.delta import bs_delta_call, leland_delta_call
from src.eval.metrics import rsqp
import torch

def demo_eval_rsqp():
    # Mini-Demo: 10 unabhängige Testbatches RSQP ± Std (synthetisch)
    rng = np.random.default_rng(7)
    rsqps = []
    for _ in range(10):
        xi = torch.tensor(rng.standard_normal(2048) * 0.5)  # künstliche Hedging-Fehler
        rsqps.append(float(rsqp(xi)))
    mean = np.mean(rsqps); std = np.std(rsqps, ddof=1)
    print(f"RSQP over 10 batches: {mean:.4f} ± {std:.4f}")

def demo_baselines():
    S=100; K=100; r=q=0; tau=63/252; sigma=0.2; kappa=0.005
    dh = bs_delta_call(S,K,r,q,sigma,tau)
    dhl = leland_delta_call(S,K,r,q,sigma,tau,kappa,rebalance_per_year=252)
    print(f"BS-Delta={dh:.4f}, Leland-Delta={dhl:.4f}")

if __name__ == "__main__":
    demo_eval_rsqp()
    demo_baselines()
