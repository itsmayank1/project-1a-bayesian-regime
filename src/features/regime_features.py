"""Point-in-time feature engineering: market, macro, flow, TDA, and SectorGCN features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from ripser import ripser

from src.data.indian_market_loader import enforce_pit


class SectorGCN(nn.Module):
    """Lightweight 2-layer Graph Convolutional Network for NSE sector co-movement (Section A7.3)."""

    def __init__(self, in_dim: int, hidden: int = 32, out_dim: int = 8, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = F.relu(adj_norm @ self.lin1(x))
        h = adj_norm @ self.lin2(h)
        return h.mean(dim=0)  # graph-level embedding for the trading day


def _normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric Kipf-Welling normalization D^{-1/2} (A + I) D^{-1/2}."""
    n = adj.shape[0]
    a_hat = adj + torch.eye(n, dtype=adj.dtype, device=adj.device)
    deg = a_hat.sum(dim=1).clamp(min=1e-6)
    d_inv_sqrt = torch.pow(deg, -0.5)
    return d_inv_sqrt[:, None] * a_hat * d_inv_sqrt[None, :]


def compute_tda_features(
    sectors_df: pd.DataFrame,
    window: int = 63,
    step: int = 1,
) -> pd.DataFrame:
    """Extract persistent homology (H0, H1) summaries from rolling sector correlation matrices (Section A7.2)."""
    rets = sectors_df.pct_change().fillna(0.0)
    n_days = len(rets)
    cols = ["tda_h0_total_pers", "tda_h0_max_pers", "tda_h1_total_pers", "tda_h1_max_pers", "tda_h1_count"]
    out = np.full((n_days, len(cols)), np.nan, dtype=float)

    vals = rets.values
    for idx in range(window, n_days, step):
        sub = vals[idx - window : idx]
        # Avoid degenerate zero-variance columns
        stds = sub.std(axis=0)
        if np.any(stds < 1e-10):
            sub = sub + np.random.default_rng(idx).normal(0, 1e-8, size=sub.shape)
        corr = np.corrcoef(sub, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        corr = np.clip(corr, -1.0, 1.0)
        dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr)))

        dgms = ripser(dist, maxdim=1, distance_matrix=True)["dgms"]
        h0 = dgms[0]
        h0_finite = h0[np.isfinite(h0[:, 1])]
        h0_pers = (h0_finite[:, 1] - h0_finite[:, 0]) if len(h0_finite) else np.array([0.0])

        h1 = dgms[1]
        h1_finite = h1[np.isfinite(h1[:, 1])] if len(h1) else np.empty((0, 2))
        h1_pers = (h1_finite[:, 1] - h1_finite[:, 0]) if len(h1_finite) else np.array([0.0])

        out[idx] = [
            float(h0_pers.sum()),
            float(h0_pers.max()),
            float(h1_pers.sum()),
            float(h1_pers.max()),
            float(len(h1_finite)),
        ]

    tda_df = pd.DataFrame(out, index=sectors_df.index, columns=cols)
    return tda_df.ffill().bfill()


def compute_sector_gcn_features(
    sectors_df: pd.DataFrame,
    window: int = 63,
    out_dim: int = 4,
) -> pd.DataFrame:
    """Compute daily SectorGCN graph embeddings over rolling sector correlation graphs (Section A7.3)."""
    rets = sectors_df.pct_change().fillna(0.0)
    vol21 = rets.rolling(21).std().fillna(0.0) * np.sqrt(252)
    mom21 = sectors_df.pct_change(21).fillna(0.0)
    mom63 = sectors_df.pct_change(63).fillna(0.0)

    gcn = SectorGCN(in_dim=4, hidden=16, out_dim=out_dim, seed=42)
    gcn.eval()

    n_days = len(sectors_df)
    emb_arr = np.zeros((n_days, out_dim), dtype=float)
    r_vals = rets.values
    v_vals = vol21.values
    m21_vals = mom21.values
    m63_vals = mom63.values

    with torch.no_grad():
        for idx in range(window, n_days):
            sub = r_vals[idx - window : idx]
            corr = np.corrcoef(sub, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0)
            adj = torch.tensor(np.maximum(corr, 0.0), dtype=torch.float32)
            adj_norm = _normalize_adj(adj)
            node_x = torch.tensor(
                np.stack([r_vals[idx], v_vals[idx], m21_vals[idx], m63_vals[idx]], axis=1),
                dtype=torch.float32,
            )
            emb_arr[idx] = gcn(node_x, adj_norm).numpy()

    cols = [f"sector_gcn_{i}" for i in range(out_dim)]
    return pd.DataFrame(emb_arr, index=sectors_df.index, columns=cols)


def flow_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct flow-channel features that distinguish FPI vs DII/SIP drivers (Section A24.2)."""
    f = pd.DataFrame(index=df.index)
    fii_std = df["FII_Equity"].rolling(60).std().replace(0.0, np.nan)
    f["fpi_z_60d"] = (df["FII_Equity"] - df["FII_Equity"].rolling(60).mean()) / fii_std
    f["sip_momentum"] = df["SIP_Monthly"].pct_change(63)
    f["flow_divergence"] = ((df["DII_Equity"] > 0) & (df["FII_Equity"] < 0)).astype(float)
    f["absorption_ratio"] = df["DII_Equity"] / (df["FII_Equity"].abs() + 1e-6)
    return f


def engineer_regime_features(
    panel_df: pd.DataFrame,
    sectors_df: pd.DataFrame | None = None,
    pit_lags: dict[str, int] | None = None,
    include_tda_gcn: bool = True,
) -> pd.DataFrame:
    """Build 35+ point-in-time regime features for Indian equity regime classification (Sections A4.5, A7, A19, A24)."""
    f = pd.DataFrame(index=panel_df.index)
    close = panel_df["NiftyClose"]
    ret1 = close.pct_change()

    # 1. Return features
    f["ret_1d"] = ret1
    f["ret_5d"] = close.pct_change(5)
    f["ret_21d"] = close.pct_change(21)
    f["ret_63d"] = close.pct_change(63)

    # 2. Trend features
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    f["ma_50_200"] = ma50.div(ma200) - 1.0
    f["above_200dma"] = (close > ma200).astype(float)
    f["dist_200dma"] = close / ma200 - 1.0

    # 3. Volatility features
    f["vol_21d"] = ret1.rolling(21).std() * np.sqrt(252)
    f["vol_63d"] = ret1.rolling(63).std() * np.sqrt(252)
    f["vol_ratio"] = f["vol_21d"] / f["vol_63d"].replace(0.0, np.nan)

    # 4. India VIX features
    vix = panel_df["IndiaVIX"]
    f["vix_level"] = vix
    f["vix_change_5d"] = vix.pct_change(5)
    vix_std = vix.rolling(252).std().replace(0.0, np.nan)
    f["vix_z"] = (vix - vix.rolling(252).mean()) / vix_std

    # 5. Breadth features
    f["adv_dec_ratio"] = panel_df["Advances"] / panel_df["Declines"].replace(0, 1)
    f["pct_above_50dma"] = panel_df["PctAbove50DMA"]
    f["new_highs_lows"] = panel_df["NewHighs"] - panel_df["NewLows"]

    # 6. Capitalisation-segmented features (IL&FS / Mid-Cap 2017-18 protection)
    f["mid_vs_large_21d"] = panel_df["NiftyMidcap100"].pct_change(21) - f["ret_21d"]
    f["small_vs_large_21d"] = panel_df["NiftySmallcap100"].pct_change(21) - f["ret_21d"]
    mid_ratio = panel_df["NiftyMidcap100"] / close.replace(0.0, np.nan)
    mid_ratio_std = mid_ratio.rolling(252).std().replace(0.0, np.nan)
    f["mid_rel_z"] = ((mid_ratio - mid_ratio.rolling(252).mean()) / mid_ratio_std).fillna(0.0)

    # 7. Macro & Global Linkages
    f["gilt_10y_change_21d"] = panel_df["Gilt10Y"].diff(21)
    f["inr_change_21d"] = panel_df["USDINR"].pct_change(21)
    inr_std = panel_df["USDINR"].rolling(60).std().replace(0.0, np.nan)
    f["usdinr_z_60d"] = (panel_df["USDINR"] - panel_df["USDINR"].rolling(60).mean()) / inr_std
    f["credit_spread"] = panel_df["AAA10Y"] - panel_df["Gilt10Y"]
    f["repo_rate_change_63d"] = panel_df["RepoRate"].diff(63)
    f["us10y_change_21d"] = panel_df["US10Y"].diff(21)
    f["dxy_change_21d"] = panel_df["DXY"].pct_change(21)
    f["brent_change_21d"] = panel_df["Brent"].pct_change(21)
    f["global_vix_spread"] = panel_df["IndiaVIX"] - panel_df["GlobalVIX"]

    # 8. Flow features
    f["fii_eq_5d"] = panel_df["FII_Equity"].rolling(5).sum()
    f["dii_eq_5d"] = panel_df["DII_Equity"].rolling(5).sum()
    f["flow_balance"] = f["dii_eq_5d"] / (f["fii_eq_5d"].abs() + 1e-6)
    flow_feats = flow_regime_features(panel_df)
    f = pd.concat([f, flow_feats], axis=1)

    # 9. Composite COVID-style crash alert count (Section C1.4)
    f["stress_channel_count"] = (
        (f["vix_z"] > 2.5).astype(int)
        + (f["pct_above_50dma"] < 25.0).astype(int)
        + (f["fpi_z_60d"] < -1.5).astype(int)
        + (f["usdinr_z_60d"] > 1.5).astype(int)
    ).astype(float)

    # 10. Topological Data Analysis (TDA) & SectorGCN features
    if include_tda_gcn and sectors_df is not None and not sectors_df.empty:
        tda_df = compute_tda_features(sectors_df, window=63, step=1)
        gcn_df = compute_sector_gcn_features(sectors_df, window=63, out_dim=4)
        f = pd.concat([f, tda_df, gcn_df], axis=1)

    # 11. Point-in-Time release lag enforcement (Section A19.1)
    if pit_lags:
        lag_map = {
            "gilt_10y_change_21d": pit_lags.get("macro_prints", 1),
            "repo_rate_change_63d": pit_lags.get("macro_prints", 1),
            "sip_momentum": pit_lags.get("amfi_sip_totals", 5),
            "fii_eq_5d": pit_lags.get("fii_dii_flows", 1),
            "dii_eq_5d": pit_lags.get("fii_dii_flows", 1),
            "fpi_z_60d": pit_lags.get("fii_dii_flows", 1),
        }
        f = enforce_pit(f, lag_map)

    return f.replace([np.inf, -np.inf], np.nan).iloc[255:].ffill().fillna(0.0)
