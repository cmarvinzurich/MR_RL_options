# tests/test_rsqp.py
import torch
from src.eval.metrics import rsqp

def test_rsqp_matches_definition():
    xi = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    # E[ xi^2 1{xi>0} ] = (1^2 + 2^2)/5 = 5/5=1 -> sqrt=1
    val = float(rsqp(xi))
    assert abs(val - 1.0) < 1e-7
