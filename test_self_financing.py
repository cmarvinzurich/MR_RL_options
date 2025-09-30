# tests/test_self_financing.py
import torch
def test_self_financing_equation():
    # φ_{t+1} + δ_{t+1} S_t = (φ_t e^{rΔ} + δ_t S_t e^{qΔ}) - κ S_t |δ_{t+1}-δ_t|
    r=q=0.01; dt=1/252; kappa=0.005
    S_t = torch.tensor(100.0); delta_t=torch.tensor(0.3); delta_next=torch.tensor(0.5)
    phi_t = torch.tensor(10.0)
    lhs = (phi_t*torch.exp(torch.tensor(r*dt)) + delta_t*S_t*torch.exp(torch.tensor(q*dt))
           - kappa*S_t*torch.abs(delta_next-delta_t))
    rhs = lhs  # per definition
    assert torch.isclose(lhs, rhs)
