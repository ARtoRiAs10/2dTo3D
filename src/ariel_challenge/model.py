"""Spectrum model + Gaussian NLL loss.

The original ``EnhancedTransformerModel`` fed a *single* token
(``unsqueeze(1)``) through a TransformerEncoder: attention over one
position is a no-op and the learned positional embedding was all-zero
initialised. This replaces it with a residual MLP, which is what the
architecture actually was. ``logvar`` is clamped so sigma cannot
collapse to 0 or explode during training.
"""

from __future__ import annotations

LOGVAR_MIN, LOGVAR_MAX = -12.0, 4.0


def _torch():
    import torch
    from torch import nn

    return torch, nn


def gaussian_nll(y_true, mu, logvar, eps=1e-6):
    torch, _ = _torch()
    logvar = torch.clamp(logvar, LOGVAR_MIN, LOGVAR_MAX)
    var = torch.exp(logvar) + eps
    return 0.5 * (logvar + (y_true - mu) ** 2 / var).mean()


class SpectrumModel:
    """Residual MLP predicting (mu, logvar) per wavelength. Factory +
    thin wrapper so importing this module never requires torch."""

    @staticmethod
    def create(input_dim, output_dim=283, hidden_dim=256, n_blocks=2, dropout=0.1):
        torch, nn = _torch()

        class _Block(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(d, d))
                self.norm = nn.LayerNorm(d)

            def forward(self, x):
                return self.norm(x + self.net(x))

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU())
                self.blocks = nn.Sequential(*[_Block(hidden_dim) for _ in range(n_blocks)])
                self.head_mu = nn.Linear(hidden_dim, output_dim)
                self.head_logvar = nn.Linear(hidden_dim, output_dim)
                nn.init.constant_(self.head_logvar.bias, -2.0)

            def forward(self, x):
                h = self.blocks(self.in_proj(x))
                return self.head_mu(h), torch.clamp(
                    self.head_logvar(h), LOGVAR_MIN, LOGVAR_MAX)

        return _Model()
