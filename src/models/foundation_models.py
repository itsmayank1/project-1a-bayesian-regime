"""Time-Series Foundation Model Integration (Chronos + Patch-Transformer) & Hybrid Bayesian Heads (Section A5)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score

from src.models.bdl_models import MCDropoutRegimeNet, _fit_torch_classifier

logger = logging.getLogger(__name__)


class PatchTransformerEmbedder(nn.Module):
    """Lightweight Decoder/Encoder Patch-Transformer (TimesFM/Moirai-style) for multi-scale return embeddings."""

    def __init__(self, patch_len: int = 16, d_model: int = 64, n_heads: int = 4, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.patch_len = patch_len
        self.proj = nn.Linear(patch_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        # Student-t / quantile-inspired multi-horizon summary head
        self.quantile_head = nn.Linear(d_model, 5)  # [q10, q25, q50, q75, q90]

    def encode_windows(self, windows: np.ndarray) -> np.ndarray:
        """windows: (N, W) array of return windows -> (N, d_model + 5) embeddings + quantile features."""
        self.eval()
        N, W = windows.shape
        n_patches = W // self.patch_len
        usable = n_patches * self.patch_len
        x = torch.tensor(windows[:, -usable:].reshape(N, n_patches, self.patch_len), dtype=torch.float32)
        # Normalize per window for scale invariance (TimesFM/Chronos discipline)
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        x_norm = (x - mean) / std
        with torch.no_grad():
            h = self.proj(x_norm)
            z = self.encoder(h)
            pooled = z.mean(dim=1)
            q_feats = self.quantile_head(pooled)
            out = torch.cat([pooled, q_feats], dim=1)
        return out.numpy()


class ChronosEmbedder:
    """Wrapper around amazon/chronos-t5-tiny with graceful fallback to multi-scale spectral token embedder."""

    def __init__(self, model_id: str = "amazon/chronos-t5-tiny") -> None:
        self.model_id = model_id
        self.pipeline: Any = None
        self.using_pretrained = False

    def load(self) -> None:
        try:
            from chronos import ChronosPipeline

            self.pipeline = ChronosPipeline.from_pretrained(
                self.model_id,
                device_map="cpu",
                torch_dtype=torch.float32,
            )
            self.using_pretrained = True
            logger.info("Loaded pretrained Chronos pipeline: %s", self.model_id)
        except Exception as exc:
            logger.warning("Chronos pretrained load unavailable (%s); using deterministic spectral-bin fallback.", exc)
            self.using_pretrained = False

    def encode_windows(self, windows: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Extract pooled Chronos embeddings for (N, W) return windows."""
        if self.pipeline is None and not self.using_pretrained:
            self.load()

        if self.using_pretrained and self.pipeline is not None:
            embs = []
            for i in range(0, len(windows), batch_size):
                ctx = torch.tensor(windows[i : i + batch_size], dtype=torch.float32)
                e, _ = self.pipeline.embed(ctx)
                # e shape: (batch, seq_len, d_model) -> pool over seq_len
                embs.append(e.mean(dim=1).detach().cpu().numpy())
            return np.vstack(embs)

        # Deterministic multi-horizon quantile & spectral-bin embedding fallback
        feats = []
        for w in windows:
            w_std = max(float(np.std(w)), 1e-6)
            w_norm = (w - np.mean(w)) / w_std
            qs = np.quantile(w_norm, np.linspace(0.05, 0.95, 19))
            fft_mag = np.abs(np.fft.rfft(w_norm[-64:]))[:16]
            roll_stats = np.array([
                np.mean(w_norm[-5:]),
                np.mean(w_norm[-21:]),
                np.std(w_norm[-21:]),
                np.mean(w_norm[-63:]),
                np.std(w_norm[-63:]),
            ])
            feats.append(np.concatenate([qs, fft_mag, roll_stats]))
        return np.vstack(feats)


class HybridFoundationRegimeModel:
    """Hybrid Architecture: Pre-trained Foundation Embedding + MC-Dropout Bayesian Head (Section A5.4)."""

    def __init__(
        self,
        embedder: Any,
        n_regimes: int = 5,
        n_mc: int = 80,
        epochs: int = 35,
        seed: int = 42,
    ) -> None:
        self.embedder = embedder
        self.n_regimes = n_regimes
        self.n_mc = n_mc
        self.epochs = epochs
        self.seed = seed
        self.head: MCDropoutRegimeNet | None = None
        self.emb_mean: np.ndarray | None = None
        self.emb_std: np.ndarray | None = None

    def encode(self, windows: np.ndarray) -> np.ndarray:
        return self.embedder.encode_windows(windows)

    def fit_embeddings(self, Z: np.ndarray, y: np.ndarray) -> "HybridFoundationRegimeModel":
        self.emb_mean = Z.mean(axis=0)
        self.emb_std = np.where(Z.std(axis=0) < 1e-8, 1.0, Z.std(axis=0))
        Z_s = (Z - self.emb_mean) / self.emb_std
        self.head = _fit_torch_classifier(
            MCDropoutRegimeNet(Z_s.shape[1], self.n_regimes, dropout_rate=0.25),
            Z_s,
            y,
            epochs=self.epochs,
            seed=self.seed,
        )
        return self

    def predict_from_embeddings(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.head is not None and self.emb_mean is not None and self.emb_std is not None
        Z_s = (Z - self.emb_mean) / self.emb_std
        Z_t = torch.tensor(Z_s, dtype=torch.float32)
        self.head.eval()
        with torch.no_grad():
            preds = np.stack(
                [F.softmax(self.head(Z_t, mc_active=True), dim=-1).numpy() for _ in range(self.n_mc)],
                axis=0,
            )
        mean = preds.mean(axis=0)
        std = preds.std(axis=0).mean(axis=1)
        return mean, std


def build_rolling_windows(series: np.ndarray, window: int = 252) -> np.ndarray:
    """Build (T - window, window) rolling matrix for foundation model encoding."""
    n = len(series)
    return np.stack([series[i - window : i] for i in range(window, n)], axis=0)


def probe_foundation_embeddings(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    y_regime_train: np.ndarray,
    y_regime_test: np.ndarray,
    target_vol_train: np.ndarray,
    target_vol_test: np.ndarray,
) -> dict[str, float]:
    """Probing diagnostics (Section A17.3): linear probe for regime separation and realized vol recovery."""
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(Z_train, y_regime_train)
    regime_probe_acc = float(accuracy_score(y_regime_test, clf.predict(Z_test)))

    reg = Ridge(alpha=1.0)
    reg.fit(Z_train, target_vol_train)
    vol_probe_r2 = float(r2_score(target_vol_test, reg.predict(Z_test)))
    return {
        "linear_probe_regime_acc": regime_probe_acc,
        "linear_probe_vol_r2": vol_probe_r2,
    }
