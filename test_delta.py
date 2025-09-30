# tests/test_delta.py
import numpy as np
from src.baselines.delta import bs_delta_call

def test_bs_delta_monotone_in_S():
    S = np.linspace(50,150,101)
    delta = bs_delta_call(S, K=100, r=0.0, q=0.0, sigma=0.2, tau=0.25)
    assert np.all(np.diff(delta) >= -1e-8)
    assert delta.min() >= 0.0 and delta.max() <= 1.0
