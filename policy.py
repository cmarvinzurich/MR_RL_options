# src/models/policy.py
from __future__ import annotations
import torch
import torch.nn as nn

class PolicyNet(nn.Module):
    """
    Feedforward-Policy mit Tanh-Output, skaliert auf Positionsband [-pos_clip, pos_clip].
    3–4 Hidden-Layer (ReLU).  
    """
    def __init__(self, state_dim: int, hidden: int = 128, depth: int = 3, pos_clip: float = 1.5):
        super().__init__()
        layers = []
        dims = [state_dim] + [hidden]*depth + [1]
        for i in range(len(dims)-2):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
        layers += [nn.Linear(dims[-2], dims[-1]), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.pos_clip = float(pos_clip)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # s: (..., state_dim)
        x = self.net(s).squeeze(-1)
        return self.pos_clip * x
