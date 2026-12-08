"""Bayesian Deep Learning for Regime Detection: MC Dropout, Variational BNN, and Deep Ensembles (Section A4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


class MCDropoutRegimeNet(nn.Module):
    """MLP Regime Classifier with permanent dropout for Monte Carlo inference (Section A4.2)."""

    def __init__(self, input_dim: int, n_regimes: int = 5, dropout_rate: float = 0.3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.out = nn.Linear(32, n_regimes)
        self.dropout_rate = dropout_rate

    def forward(self, x: torch.Tensor, mc_active: bool = True) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=self.dropout_rate, training=mc_active)
        h = F.relu(self.fc2(h))
        h = F.dropout(h, p=self.dropout_rate, training=mc_active)
        h = F.relu(self.fc3(h))
        h = F.dropout(h, p=self.dropout_rate, training=mc_active)
        return self.out(h)


class VariationalLinear(nn.Module):
    """Mean-field Variational Bayesian Linear layer with local reparameterization (Section A4.3)."""

    def __init__(self, in_features: int, out_features: int, prior_std: float = 1.0) -> None:
        super().__init__()
        self.w_mu = nn.Parameter(torch.empty(out_features, in_features).normal_(0, 0.05))
        self.w_rho = nn.Parameter(torch.full((out_features, in_features), -3.0))
        self.b_mu = nn.Parameter(torch.zeros(out_features))
        self.b_rho = nn.Parameter(torch.full((out_features,), -3.0))
        self.prior_std = prior_std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_sig = F.softplus(self.w_rho)
        b_sig = F.softplus(self.b_rho)
        w = self.w_mu + w_sig * torch.randn_like(self.w_mu)
        b = self.b_mu + b_sig * torch.randn_like(self.b_mu)
        out = F.linear(x, w, b)

        # Analytical KL(q(w) || N(0, prior_std^2))
        kl_w = 0.5 * torch.sum(
            (w_sig**2 + self.w_mu**2) / (self.prior_std**2)
            - 1.0
            - 2.0 * torch.log(w_sig / self.prior_std + 1e-8)
        )
        kl_b = 0.5 * torch.sum(
            (b_sig**2 + self.b_mu**2) / (self.prior_std**2)
            - 1.0
            - 2.0 * torch.log(b_sig / self.prior_std + 1e-8)
        )
        return out, kl_w + kl_b


class VariationalRegimeNet(nn.Module):
    """Mean-field Variational Bayesian Neural Network for regime classification (Section A4.3)."""

    def __init__(self, input_dim: int, n_regimes: int = 5) -> None:
        super().__init__()
        self.v1 = VariationalLinear(input_dim, 128)
        self.v2 = VariationalLinear(128, 64)
        self.v3 = VariationalLinear(64, n_regimes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, kl1 = self.v1(x)
        h = F.relu(h)
        h, kl2 = self.v2(h)
        h = F.relu(h)
        logits, kl3 = self.v3(h)
        return logits, kl1 + kl2 + kl3


class DeterministicRegimeNet(nn.Module):
    """Single member of a Deep Ensemble (Section A4.4)."""

    def __init__(self, input_dim: int, n_regimes: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_regimes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _fit_torch_classifier(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    is_variational: bool = False,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    X_t = torch.tensor(X_tr, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.long)
    n_samples = len(X_t)
    kl_weight = 1.0 / max(n_samples, 1)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_t[idx], y_t[idx]
            opt.zero_grad()
            if is_variational:
                logits, kl = model(xb)
                loss = F.cross_entropy(logits, yb) + kl_weight * kl
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
    return model


class BDLRegimeSuite:
    """Unified wrapper for MC Dropout, Variational BNN, and Deep Ensemble with epistemic/aleatoric split."""

    def __init__(
        self,
        n_regimes: int = 5,
        n_mc_samples: int = 100,
        n_ensemble: int = 8,
        epochs: int = 35,
        seed: int = 42,
    ) -> None:
        self.n_regimes = n_regimes
        self.n_mc_samples = n_mc_samples
        self.n_ensemble = n_ensemble
        self.epochs = epochs
        self.seed = seed
        self.scaler = StandardScaler()
        self.mc_model: MCDropoutRegimeNet | None = None
        self.vi_model: VariationalRegimeNet | None = None
        self.ensemble: list[DeterministicRegimeNet] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BDLRegimeSuite":
        X_s = self.scaler.fit_transform(X)
        d = X_s.shape[1]

        self.mc_model = _fit_torch_classifier(
            MCDropoutRegimeNet(d, self.n_regimes, dropout_rate=0.3),
            X_s,
            y,
            epochs=self.epochs,
            seed=self.seed,
        )
        self.vi_model = _fit_torch_classifier(
            VariationalRegimeNet(d, self.n_regimes),
            X_s,
            y,
            epochs=self.epochs,
            is_variational=True,
            seed=self.seed + 1,
        )
        self.ensemble = [
            _fit_torch_classifier(
                DeterministicRegimeNet(d, self.n_regimes),
                X_s,
                y,
                epochs=self.epochs,
                seed=self.seed + 10 + m * 17,
            )
            for m in range(self.n_ensemble)
        ]
        return self

    @staticmethod
    def _decompose_uncertainty(preds: np.ndarray) -> dict[str, np.ndarray]:
        """Separate epistemic (ensemble disagreement std) and aleatoric (predictive entropy) uncertainty."""
        mean = np.clip(preds.mean(axis=0), 1e-9, 1.0)
        mean = mean / mean.sum(axis=1, keepdims=True)
        epistemic_std = preds.std(axis=0).mean(axis=1)
        # Predictive entropy minus expected entropy = mutual information (epistemic),
        # expected per-member entropy = aleatoric
        per_member_ent = -np.sum(np.clip(preds, 1e-9, 1.0) * np.log(np.clip(preds, 1e-9, 1.0)), axis=2)
        aleatoric_ent = per_member_ent.mean(axis=0)
        return {
            "probs": mean,
            "epistemic": epistemic_std,
            "aleatoric": aleatoric_ent,
        }

    def predict_mc_dropout(self, X: np.ndarray) -> dict[str, np.ndarray]:
        assert self.mc_model is not None
        X_t = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        self.mc_model.eval()
        with torch.no_grad():
            preds = np.stack(
                [F.softmax(self.mc_model(X_t, mc_active=True), dim=-1).numpy() for _ in range(self.n_mc_samples)],
                axis=0,
            )
        return self._decompose_uncertainty(preds)

    def predict_variational(self, X: np.ndarray) -> dict[str, np.ndarray]:
        assert self.vi_model is not None
        X_t = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        self.vi_model.eval()
        with torch.no_grad():
            preds = np.stack(
                [F.softmax(self.vi_model(X_t)[0], dim=-1).numpy() for _ in range(self.n_mc_samples)],
                axis=0,
            )
        return self._decompose_uncertainty(preds)

    def predict_ensemble(self, X: np.ndarray) -> dict[str, np.ndarray]:
        assert len(self.ensemble) > 0
        X_t = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        preds_list = []
        with torch.no_grad():
            for m in self.ensemble:
                m.eval()
                preds_list.append(F.softmax(m(X_t), dim=-1).numpy())
        preds = np.stack(preds_list, axis=0)
        return self._decompose_uncertainty(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Default probability prediction (Deep Ensemble mean) for SHAP & conformal wrappers."""
        return self.predict_ensemble(X)["probs"]
