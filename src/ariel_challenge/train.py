"""Training loop with a real validation split and best-checkpoint restore.

Original notebook: trained on 30 planets for a fixed 5 epochs, no
validation, then saved whatever the last epoch produced as
``best_model.pth``.
"""

from __future__ import annotations

import copy


def train_model(model, train_xy, val_xy=None, *, epochs=30, lr=1e-3,
                batch_size=32, patience=6, seed=42, device=None, log=print):
    import torch
    from torch import optim
    from torch.utils.data import DataLoader, TensorDataset

    from .model import gaussian_nll

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = model.to(device)
    opt = optim.AdamW(model.parameters(), lr=lr)

    def loader(xy):
        x, y = xy
        return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)

    def evaluate(xy):
        if xy is None:
            return None
        model.eval()
        x, y = [t.to(device) for t in xy]
        with torch.no_grad():
            mu, logvar = model(x)
            return gaussian_nll(y, mu, logvar).item()

    best_val, best_state, bad = float("inf"), None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for x, y in loader(train_xy):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            mu, logvar = model(x)
            loss = gaussian_nll(y, mu, logvar)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = evaluate(val_xy)
        rec = {"epoch": epoch + 1, "train_nll": sum(losses) / max(len(losses), 1),
               "val_nll": val}
        history.append(rec)
        log(f"epoch {epoch+1}: train_nll={rec['train_nll']:.4f} val_nll={val}")
        if val is not None and val < best_val:
            best_val, bad = val, 0
            best_state = copy.deepcopy(model.state_dict())
        elif val is not None:
            bad += 1
            if bad >= patience:
                log(f"early stopping at epoch {epoch+1} (best val_nll={best_val:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict(model, x, device=None, batch_size=256):
    import numpy as np
    import torch

    device = device or next(model.parameters()).device
    model.eval()
    mus, sigmas = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            mu, logvar = model(x[i:i + batch_size].to(device))
            mus.append(mu.cpu().numpy())
            sigmas.append(torch.exp(0.5 * logvar).cpu().numpy())
    return np.vstack(mus), np.vstack(sigmas)
