"""Refactored ReMAP architectures and strictly leak-free statistical/hybrid engines.

Includes:
- ReMAPPhysFiLMNet: Compact (~6.8k-7.0k params) physics-guided network combining
  coarse-grid smooth MOS, 4-deg wide atmospheric CNN + wide EOF shortcut,
  zero-initialized bounded Ocean-FiLM with conditioning dropout, and low-rank K=16 Spatial-EOF head.
- ReMAPConcatNet: Capacity-matched concatenation control replacing FiLM + oc_eof.
- LeakFreeRecencyTransferEngine: Refactored MAS transfer in sqrt_std space with strict in-fold CV.
- LeakFreeSeasonalStackingEngine: Fixed simplex seasonal stacking with genuine in-fold OOF scoring.
- Analytical PhysMOS helpers (fit_locmos_regime, fit_global_tele_regime).
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from ReMAP.targets_and_metrics import weighted_spatial_acc_series

SOURCE_NAMES = ("ECMWF", "NCEP", "JMA")
SEASON_BY_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_eof_grid(y_tr_v: np.ndarray, valid_mask: np.ndarray, k: int = 16) -> torch.Tensor:
    yc = y_tr_v - y_tr_v.mean(axis=0, keepdims=True)
    pca = PCA(n_components=min(k, len(yc) - 2), svd_solver="randomized", random_state=42).fit(yc)
    scales = np.sqrt(np.maximum(pca.explained_variance_, 1e-6))[:, None]
    modes = pca.components_ * scales
    grid = np.zeros((modes.shape[0], 120, 140), dtype=np.float32)
    grid[:, valid_mask] = modes.astype(np.float32)
    return torch.from_numpy(grid)


class _SynopticBaseMixin(nn.Module):
    """Shared coarse-grid MOS anchor and wide atmospheric synoptic encoder."""

    def _init_backbone(self, wide_ch: int, wide_eof_dim: int, local_ch: int, eof_basis_grid: torch.Tensor, dropout: float):
        self.register_buffer("eof_basis", eof_basis_grid)
        self.w_mos = nn.Parameter(torch.zeros(1, local_ch, 8, 10))
        with torch.no_grad():
            self.w_mos[:, 0].fill_(0.05)
        self.b_mos = nn.Parameter(torch.zeros(1, 1, 8, 10))

        self.atm_cnn = nn.Sequential(
            nn.Conv2d(wide_ch, 10, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 10),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AvgPool2d(2),
            nn.Conv2d(10, 12, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 12),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(12 * 6, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )
        self.wide_eof_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(wide_eof_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

    def mos_reg(self) -> torch.Tensor:
        t = self.w_mos
        lap = (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()
        return 3.0 * lap + 2.0 * t.pow(2).mean() + 1.0 * self.b_mos.pow(2).mean()

    def _encode_base_and_atm(self, xw_4deg: torch.Tensor, xw_eof: torch.Tensor, xl_120: torch.Tensor):
        Wf = F.interpolate(self.w_mos, size=(120, 140), mode="bilinear", align_corners=False)
        bf = F.interpolate(self.b_mos, size=(120, 140), mode="bilinear", align_corners=False)
        base = torch.sum(xl_120 * Wf, dim=1, keepdim=True) + bf
        h = torch.cat([self.atm_cnn(xw_4deg), self.wide_eof_proj(xw_eof)], dim=1)
        return base, h


class ReMAPPhysFiLMNet(_SynopticBaseMixin):
    """Physics-guided wide-domain Ocean-FiLM network (~6.8k-7.0k params)."""

    def __init__(
        self,
        wide_ch: int,
        wide_eof_dim: int,
        local_ch: int,
        eof_basis_grid: torch.Tensor,
        ocean_dim: int = 10,
        use_ocean_film: bool = True,
        dropout: float = 0.45,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self._init_backbone(wide_ch, wide_eof_dim, local_ch, eof_basis_grid, dropout)
        K = eof_basis_grid.shape[0]
        self.use_ocean_film = use_ocean_film
        self.cond_drop = cond_drop
        syn_dim = 32

        if use_ocean_film:
            self.oc_enc = nn.Sequential(
                nn.Dropout(dropout * 0.5),
                nn.Linear(ocean_dim + 4, 10),
                nn.LayerNorm(10),
                nn.GELU(),
            )
            self.oc_film = nn.Linear(10, syn_dim * 2)
            self.oc_eof = nn.Linear(10, K)
            nn.init.zeros_(self.oc_film.weight)
            nn.init.zeros_(self.oc_film.bias)
            nn.init.zeros_(self.oc_eof.weight)
            nn.init.zeros_(self.oc_eof.bias)

        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(syn_dim + 4, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

    def forward(
        self,
        xw_4deg: torch.Tensor,
        xw_eof: torch.Tensor,
        xl_120: torch.Tensor,
        season: torch.Tensor,
        oc: torch.Tensor,
    ) -> torch.Tensor:
        base, h = self._encode_base_and_atm(xw_4deg, xw_eof, xl_120)
        oc_eof = 0.0
        if self.use_ocean_film:
            oi = oc
            if self.training and self.cond_drop > 0:
                keep = (torch.rand(oi.shape[0], 1, device=oi.device) >= self.cond_drop).float()
                oi = oi * keep
            oh = self.oc_enc(torch.cat([oi, season], dim=1))
            g, b = self.oc_film(oh).chunk(2, dim=1)
            h = h * (1.0 + 0.4 * torch.tanh(g)) + 0.4 * torch.tanh(b)
            oc_eof = self.oc_eof(oh)

        coeffs = self.eof_head(torch.cat([h, season], dim=1)) + oc_eof
        syn = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]
        return base + syn


class ReMAPConcatNet(_SynopticBaseMixin):
    """Capacity-matched Ocean-Concatenation control (no FiLM multiplicative gate)."""

    def __init__(
        self,
        wide_ch: int,
        wide_eof_dim: int,
        local_ch: int,
        eof_basis_grid: torch.Tensor,
        ocean_dim: int = 10,
        dropout: float = 0.45,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self._init_backbone(wide_ch, wide_eof_dim, local_ch, eof_basis_grid, dropout)
        K = eof_basis_grid.shape[0]
        self.cond_drop = cond_drop
        self.oc_enc = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(ocean_dim + 4, 10),
            nn.LayerNorm(10),
            nn.GELU(),
        )
        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(32 + 10 + 4, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

    def forward(
        self,
        xw_4deg: torch.Tensor,
        xw_eof: torch.Tensor,
        xl_120: torch.Tensor,
        season: torch.Tensor,
        oc: torch.Tensor,
    ) -> torch.Tensor:
        base, h = self._encode_base_and_atm(xw_4deg, xw_eof, xl_120)
        oi = oc
        if self.training and self.cond_drop > 0:
            keep = (torch.rand(oi.shape[0], 1, device=oi.device) >= self.cond_drop).float()
            oi = oi * keep
        oh = self.oc_enc(torch.cat([oi, season], dim=1))
        coeffs = self.eof_head(torch.cat([h, oh, season], dim=1))
        syn = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]
        return base + syn


def train_phys_gpu(
    model_fn,
    xw_tr, xe_tr, xl_tr, s_tr, oc_tr, y_tr,
    xw_ev, xe_ev, xl_ev, s_ev, oc_ev,
    w_flat_t, valid_flat_t, device,
    seeds=(42, 43, 44, 45, 46),
    epochs=40, batch_size=24, lr=1.0e-3, wd_base=0.8, wd_wide=1.5, wd_ocean=2.0,
    noise_std=0.22, mixup_prob=0.35, reg_weight=1.2,
    shuffle_ocean_train: bool = False,
    return_models: bool = False,
):
    """Zero-peek CosineAnnealingLR + EMA multi-seed trainer."""
    xw_t = torch.from_numpy(xw_tr).to(device)
    xe_t = torch.from_numpy(xe_tr).to(device)
    xl_t = torch.from_numpy(xl_tr).to(device)
    s_t = torch.from_numpy(s_tr).to(device)
    oc_t = torch.from_numpy(oc_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)
    ev_t = tuple(torch.from_numpy(a).to(device) for a in (xw_ev, xe_ev, xl_ev, s_ev, oc_ev))

    N = len(xw_t)
    bs = min(batch_size, max(8, N // 4))
    preds, models_cpu = [], []
    n_params = 0

    for seed in seeds:
        set_seed(seed)
        model = model_fn().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        ema = copy.deepcopy(model).to(device)
        ema_decay = 0.94

        oc_use = oc_t[torch.from_numpy(np.random.default_rng(seed + 999).permutation(N)).to(device)] if shuffle_ocean_train else oc_t

        g_oc, g_wide, g_base = [], [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "oc_" in pname:
                g_oc.append(p)
            elif "wide_eof" in pname or "atm_cnn" in pname or "eof_head" in pname:
                g_wide.append(p)
            else:
                g_base.append(p)
        groups = [{"params": g_base, "weight_decay": wd_base}, {"params": g_wide, "weight_decay": wd_wide}]
        if g_oc:
            groups.append({"params": g_oc, "weight_decay": wd_ocean})

        opt = torch.optim.AdamW(groups, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        for _ in range(epochs):
            model.train()
            perm_all = torch.randperm(N, device=device)
            for start in range(0, N - bs + 1, bs):
                idx = perm_all[start:start + bs]
                xw = xw_t[idx] + noise_std * torch.randn_like(xw_t[idx])
                xe = xe_t[idx] + noise_std * torch.randn_like(xe_t[idx])
                xl = xl_t[idx] + (noise_std * 0.5) * torch.randn_like(xl_t[idx])
                sb = s_t[idx]
                oc = oc_use[idx] + noise_std * torch.randn_like(oc_use[idx])
                yb = y_t[idx]
                if mixup_prob > 0 and torch.rand(1).item() < mixup_prob:
                    lam = float(np.random.beta(0.4, 0.4))
                    mp = torch.randperm(bs, device=device)
                    xw = lam * xw + (1.0 - lam) * xw[mp]
                    xe = lam * xe + (1.0 - lam) * xe[mp]
                    xl = lam * xl + (1.0 - lam) * xl[mp]
                    sb = lam * sb + (1.0 - lam) * sb[mp]
                    oc = lam * oc + (1.0 - lam) * oc[mp]
                    yb = lam * yb + (1.0 - lam) * yb[mp]

                opt.zero_grad(set_to_none=True)
                pred = model(xw, xe, xl, sb, oc)
                pf = pred[:, 0].reshape(bs, -1)[:, valid_flat_t]
                yf = yb[:, 0].reshape(bs, -1)[:, valid_flat_t]
                loss = torch.sum(w_flat_t[None, :] * (pf - yf).pow(2), dim=1).mean()
                loss = loss + reg_weight * model.mos_reg()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
            sched.step()

        ema.eval()
        with torch.no_grad():
            preds.append(ema(*ev_t)[:, 0].cpu().numpy())
        if return_models:
            models_cpu.append(ema.cpu())

    if return_models:
        return np.mean(preds, axis=0), n_params, models_cpu
    return np.mean(preds, axis=0), n_params


def _smooth_map_v(vec: np.ndarray, valid_mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return vec
    wm = valid_mask.astype(np.float64)
    den = np.maximum(gaussian_filter(wm, sigma=sigma), 1e-6)
    g = np.zeros((120, 140), dtype=np.float64)
    g[valid_mask] = vec
    return (gaussian_filter(g, sigma=sigma) / den)[valid_mask]


def fit_locmos_regime(feat_tr, y_tr, feat_ev, valid_mask, reg_alpha=10.0, sm_sig=3.0) -> np.ndarray:
    N_tr, C, _ = feat_tr.shape
    XtX = np.einsum("tcn,tdn->ncd", feat_tr, feat_tr) + (reg_alpha * N_tr) * np.eye(C)[None, :, :]
    XtY = np.einsum("tcn,tn->nc", feat_tr, y_tr)
    B = np.linalg.solve(XtX, XtY[:, :, None])[:, :, 0]
    if sm_sig > 0:
        for c in range(C):
            B[:, c] = _smooth_map_v(B[:, c], valid_mask, sm_sig)
    return np.einsum("tcn,nc->tn", feat_ev, B)


def fit_global_tele_regime(X_tr, y_tr, X_ev, valid_mask, reg_alpha=15.0, sm_sig=3.5) -> np.ndarray:
    N_tr, D = X_tr.shape
    x_mu = X_tr.mean(0, keepdims=True)
    y_mu = y_tr.mean(0, keepdims=True)
    Xc = X_tr - x_mu
    Yc = y_tr - y_mu
    B = np.linalg.solve(Xc.T @ Xc + (reg_alpha * N_tr) * np.eye(D), Xc.T @ Yc)
    if sm_sig > 0:
        for d in range(D):
            B[d] = _smooth_map_v(B[d], valid_mask, sm_sig)
    return (X_ev - x_mu) @ B + y_mu


def _weighted_row_norm(arr: np.ndarray, w: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)
    m = np.sum(a * w64[None, :], axis=1, keepdims=True)
    c = a - m
    v = np.sum((c ** 2) * w64[None, :], axis=1, keepdims=True)
    return (c / np.sqrt(np.maximum(v, 1e-12))).astype(np.float32)


def _simplex_weights_grid(step: float = 0.05) -> np.ndarray:
    units = int(round(1.0 / step))
    rows = []
    for ec in range(units + 1):
        for nc in range(units - ec + 1):
            for rec in range(units - ec - nc + 1):
                rows.append((ec, nc, rec, units - ec - nc - rec))
    return np.asarray(rows, dtype=np.float32) / units


def _score_weights_sufficient(sources: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    sc = sources - sources.mean(axis=2, keepdims=True)
    tc = target - target.mean(axis=1, keepdims=True)
    st = np.einsum("nkp,np->nk", sc, tc, optimize=True)
    sg = np.einsum("nkp,nlp->nkl", sc, sc, optimize=True)
    t_norm2 = np.sum(tc ** 2, axis=1)
    num = st @ weights.T
    pred_norm2 = np.einsum("mk,nkl,ml->nm", weights, sg, weights, optimize=True)
    den = np.sqrt(np.maximum(pred_norm2, 0.0) * np.maximum(t_norm2[:, None], 0.0))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0).mean(axis=0)


class LeakFreeRecencyTransferEngine:
    """Refactored MAS (ECMWF+NCEP+JMA) Ridge transfer in sqrt_std space with nested inner OOS."""

    def __init__(self, w: np.ndarray, n_inner_splits: int = 4, inner_test_size: int = 21):
        self.w = w
        self.n_inner_splits = n_inner_splits
        self.inner_test_size = inner_test_size

    def _prepare_pair_fold(
        self,
        tr_idx: np.ndarray,
        ev_idx: np.ndarray,
        ec_v: np.ndarray,
        ncep_v: np.ndarray,
        jma_v: np.ndarray,
        y_v: np.ndarray,
        dates: pd.DatetimeIndex,
    ) -> dict:
        sources = [("ECMWF", ec_v), ("NCEP", ncep_v), ("JMA", jma_v)]
        in_rows, tgts, src_ids, s_dates = [], [], [], []
        for sid, (_, arr) in enumerate(sources):
            for idx in tr_idx:
                if np.isfinite(arr[idx]).all():
                    in_rows.append(_weighted_row_norm(arr[idx : idx + 1], self.w)[0])
                    tgts.append(_weighted_row_norm(y_v[idx : idx + 1], self.w)[0])
                    src_ids.append(sid)
                    s_dates.append(dates[idx])

        tr_in = np.stack(in_rows)
        tr_tgt = np.stack(tgts)
        tr_src = np.asarray(src_ids)

        ev_in = _weighted_row_norm(ec_v[ev_idx], self.w)
        ev_tgt = _weighted_row_norm(y_v[ev_idx], self.w)

        max_c = min(40, len(tr_in) - 1, tr_in.shape[1])
        in_pca = PCA(n_components=max_c, svd_solver="randomized", whiten=True, random_state=42)
        tr_scores = in_pca.fit_transform(tr_in)
        ev_scores = in_pca.transform(ev_in)

        first_by_date = {}
        for i, d in enumerate(s_dates):
            first_by_date.setdefault(d, i)
        uniq = np.asarray(list(first_by_date.values()))
        tgt_pca = PCA(n_components=0.40, svd_solver="full").fit(tr_tgt[uniq])

        cal_tr = np.column_stack([
            np.sin([2.0 * np.pi * d.month / 12.0 for d in s_dates]),
            np.cos([2.0 * np.pi * d.month / 12.0 for d in s_dates]),
        ]).astype(np.float32)
        ev_dates = [dates[i] for i in ev_idx]
        cal_ev = np.column_stack([
            np.sin([2.0 * np.pi * d.month / 12.0 for d in ev_dates]),
            np.cos([2.0 * np.pi * d.month / 12.0 for d in ev_dates]),
        ]).astype(np.float32)
        oh_tr = np.eye(len(SOURCE_NAMES), dtype=np.float32)[tr_src]
        oh_ev = np.eye(len(SOURCE_NAMES), dtype=np.float32)[np.zeros(len(ev_dates), dtype=np.int64)]
        latest = max(s_dates)
        ages = np.asarray([(latest.year - d.year) * 12 + latest.month - d.month for d in s_dates], dtype=np.float64)
        is_djf_ev = np.asarray([SEASON_BY_MONTH[d.month] == "DJF" for d in ev_dates], dtype=bool)

        return {
            "tr_scores": tr_scores,
            "tgt_scores": tgt_pca.transform(tr_tgt),
            "tr_src": tr_src,
            "cal_tr": cal_tr,
            "cal_ev": cal_ev,
            "oh_tr": oh_tr,
            "oh_ev": oh_ev,
            "ages": ages,
            "is_djf_ev": is_djf_ev,
            "tgt_pca": tgt_pca,
            "ev_scores": ev_scores,
            "ev_in": ev_in,
            "ev_tgt": ev_tgt,
        }

    def _fit_mapped(self, fold: dict, n_comp: int, alpha: float, aux_w: float, hl: int) -> np.ndarray:
        n_comp = min(n_comp, fold["tr_scores"].shape[1])
        X_tr = np.concatenate([fold["tr_scores"][:, :n_comp], fold["cal_tr"], fold["oh_tr"]], axis=1)
        X_ev = np.concatenate([fold["ev_scores"][:, :n_comp], fold["cal_ev"], fold["oh_ev"]], axis=1)

        sw = np.where(fold["tr_src"] == 0, 1.0, aux_w).astype(np.float64)
        if hl > 0:
            sw *= np.power(0.5, fold["ages"] / hl)
            sw *= len(sw) / sw.sum()

        reg = Ridge(alpha=alpha).fit(X_tr, fold["tgt_scores"], sample_weight=sw)
        return _weighted_row_norm(fold["tgt_pca"].inverse_transform(reg.predict(X_ev)), self.w)

    def _blend_mapped(self, fold: dict, mapped: np.ndarray, map_w: float, winter_anchor: bool = False) -> np.ndarray:
        if winter_anchor:
            mw = np.where(fold["is_djf_ev"], min(map_w, 0.25), map_w).astype(np.float32)[:, None]
        else:
            mw = map_w
        return (1.0 - mw) * fold["ev_in"] + mw * mapped

    def _predict_spec(self, fold: dict, spec: tuple, winter_anchor: bool = False) -> np.ndarray:
        n_comp, alpha, aux_w, map_w, hl = spec
        mapped = self._fit_mapped(fold, n_comp, alpha, aux_w, hl)
        return self._blend_mapped(fold, mapped, map_w, winter_anchor)

    def fit_predict(
        self,
        tr_idx: np.ndarray,
        ev_idx: np.ndarray,
        ec_v: np.ndarray,
        ncep_v: np.ndarray,
        jma_v: np.ndarray,
        y_v: np.ndarray,
        dates: pd.DatetimeIndex,
        fixed_spec: tuple | None = None,
        winter_anchor: bool = False,
    ) -> dict:
        tscv = TimeSeriesSplit(n_splits=self.n_inner_splits, test_size=self.inner_test_size)
        inner_folds = [
            self._prepare_pair_fold(tr_idx[itr], tr_idx[iva], ec_v, ncep_v, jma_v, y_v, dates)
            for itr, iva in tscv.split(tr_idx)
        ]
        outer_fold = self._prepare_pair_fold(tr_idx, ev_idx, ec_v, ncep_v, jma_v, y_v, dates)

        fw = (np.arange(len(inner_folds)) + 1.0) ** 2
        fw /= fw.sum()

        if fixed_spec is None:
            combo_keys = [
                (nc, al, aw, hl)
                for nc in (10, 20, 40)
                for al in (10.0, 100.0, 1000.0)
                for aw in (0.25, 0.5, 1.0)
                for hl in (0, 60, 120)
            ]

            def _eval_combo(cfg: tuple) -> Tuple[tuple, float]:
                nc, al, aw, hl = cfg
                mapped_folds = [self._fit_mapped(f, nc, al, aw, hl) for f in inner_folds]
                c_best_mw, c_best_sc = 0.25, -1e9
                for mw in (0.25, 0.5, 0.75, 1.0):
                    accs = [
                        float(np.mean(weighted_spatial_acc_series(
                            self._blend_mapped(f, mp, mw, winter_anchor), f["ev_tgt"], self.w
                        )))
                        for f, mp in zip(inner_folds, mapped_folds)
                    ]
                    sc = float(np.sum(np.asarray(accs) * fw))
                    if sc > c_best_sc:
                        c_best_sc, c_best_mw = sc, mw
                return (nc, al, aw, c_best_mw, hl), c_best_sc

            with ThreadPoolExecutor(max_workers=4) as tex:
                candidates = list(tex.map(_eval_combo, combo_keys))
            best_spec, _ = max(candidates, key=lambda x: x[1])
        else:
            best_spec = fixed_spec

        oof_preds = np.concatenate([self._predict_spec(f, best_spec, winter_anchor) for f in inner_folds], axis=0)
        oof_tgts = np.concatenate([f["ev_tgt"] for f in inner_folds], axis=0)
        test_pred = self._predict_spec(outer_fold, best_spec, winter_anchor)
        return {
            "best_spec": best_spec,
            "oof_preds": oof_preds,
            "oof_tgts": oof_tgts,
            "test_pred": test_pred,
        }


class LeakFreeSeasonalStackingEngine:
    """Strictly in-fold seasonal simplex stacking (fixes both U_Net_3D OOF leaks)."""

    def __init__(self, w: np.ndarray, n_inner_splits: int = 4, inner_test_size: int = 21):
        self.w = w
        self.weights_grid = _simplex_weights_grid(0.05)
        self.n_inner_splits = n_inner_splits
        self.inner_test_size = inner_test_size

    def _build_lag_sources(
        self,
        indices: np.ndarray,
        dates: pd.DatetimeIndex,
        lead: int,
        ec_v: np.ndarray,
        ncep_v: np.ndarray,
        y_v: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        date_to_pos = {d: i for i, d in enumerate(dates)}
        lag_end = max(lead + 1, 2)
        sources = []
        targets = []
        for idx in indices:
            d = dates[idx]
            ec_r = _weighted_row_norm(ec_v[idx : idx + 1], self.w)[0]
            nc_r = _weighted_row_norm(ncep_v[idx : idx + 1], self.w)[0] if np.isfinite(ncep_v[idx]).all() else ec_r
            rec_list = []
            for off in (0, 1, 2):
                ld = d - pd.DateOffset(months=lag_end + off)
                if ld in date_to_pos:
                    rec_list.append(_weighted_row_norm(y_v[date_to_pos[ld] : date_to_pos[ld] + 1], self.w)[0])
            rec_r = np.mean(rec_list, axis=0) if rec_list else np.zeros_like(ec_r)
            ann_d = d - pd.DateOffset(months=12)
            ann_r = _weighted_row_norm(y_v[date_to_pos[ann_d] : date_to_pos[ann_d] + 1], self.w)[0] if ann_d in date_to_pos else np.zeros_like(ec_r)
            sources.append(np.stack([ec_r, nc_r, rec_r, ann_r], axis=0))
            targets.append(_weighted_row_norm(y_v[idx : idx + 1], self.w)[0])
        return np.stack(sources).astype(np.float32), np.stack(targets).astype(np.float32)

    def _fit_season_weights(self, src_tr: np.ndarray, tgt_tr: np.ndarray, d_tr: pd.DatetimeIndex, penalty: float) -> dict:
        selected = {}
        shrink = penalty * np.sum((self.weights_grid - np.asarray([1.0, 0.0, 0.0, 0.0])) ** 2, axis=1)
        for season in ("DJF", "MAM", "JJA", "SON"):
            sm = np.asarray([SEASON_BY_MONTH[d.month] == season for d in d_tr])
            if sm.sum() < 3:
                selected[season] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                accs = _score_weights_sufficient(src_tr[sm], tgt_tr[sm], self.weights_grid)
                selected[season] = self.weights_grid[int(np.argmax(accs - shrink))]
        return selected

    def _apply_season_weights(self, src: np.ndarray, dates: pd.DatetimeIndex, sel: dict) -> np.ndarray:
        out = np.empty((len(dates), src.shape[2]), dtype=np.float32)
        for i, d in enumerate(dates):
            w_s = sel[SEASON_BY_MONTH[d.month]]
            out[i] = np.sum(src[i] * w_s[:, None], axis=0)
        return _weighted_row_norm(out, self.w)

    def fit_predict(
        self,
        tr_idx: np.ndarray,
        ev_idx: np.ndarray,
        lead: int,
        ec_v: np.ndarray,
        ncep_v: np.ndarray,
        y_v: np.ndarray,
        dates: pd.DatetimeIndex,
    ) -> dict:
        src_tr_all, tgt_tr_all = self._build_lag_sources(tr_idx, dates, lead, ec_v, ncep_v, y_v)
        src_ev, _ = self._build_lag_sources(ev_idx, dates, lead, ec_v, ncep_v, y_v)

        tscv = TimeSeriesSplit(n_splits=self.n_inner_splits, test_size=self.inner_test_size)
        splits = list(tscv.split(tr_idx))
        fw = (np.arange(len(splits)) + 1.0) ** 2
        fw /= fw.sum()

        best_pen, best_score = 0.01, -1e9
        for pen in (0.0, 0.005, 0.01, 0.02, 0.05):
            fold_accs = []
            for itr, iva in splits:
                sel = self._fit_season_weights(src_tr_all[itr], tgt_tr_all[itr], dates[tr_idx[itr]], pen)
                pred_val = self._apply_season_weights(src_tr_all[iva], dates[tr_idx[iva]], sel)
                fold_accs.append(float(np.mean(weighted_spatial_acc_series(pred_val, tgt_tr_all[iva], self.w))))
            sc = float(np.sum(np.asarray(fold_accs) * fw))
            if sc > best_score:
                best_score, best_pen = sc, pen

        # Strictly per-fold OOF predictions (ZERO full-train weight leakage!)
        oof_preds = []
        for itr, iva in splits:
            sel_f = self._fit_season_weights(src_tr_all[itr], tgt_tr_all[itr], dates[tr_idx[itr]], best_pen)
            oof_preds.append(self._apply_season_weights(src_tr_all[iva], dates[tr_idx[iva]], sel_f))

        sel_full = self._fit_season_weights(src_tr_all, tgt_tr_all, dates[tr_idx], best_pen)
        test_pred = self._apply_season_weights(src_ev, dates[ev_idx], sel_full)
        return {
            "best_penalty": best_pen,
            "selected_weights": {k: v.tolist() for k, v in sel_full.items()},
            "oof_preds": np.concatenate(oof_preds, axis=0),
            "test_pred": test_pred,
        }


def select_oof_blend_weights(
    pred_a_oof: np.ndarray,
    pred_b_oof: np.ndarray,
    tgt_oof: np.ndarray,
    w: np.ndarray,
    fold_size: int = 21,
) -> float:
    """Select convex blend alpha*A + (1-alpha)*B maximizing weighted OOF spatial ACC."""
    n = len(pred_a_oof)
    n_folds = max(1, n // fold_size)
    fold_ids = np.minimum(np.arange(n) // fold_size, n_folds - 1)
    sw = (fold_ids + 1.0) ** 2
    sw /= sw.sum()

    a_n = _weighted_row_norm(pred_a_oof, w)
    b_n = _weighted_row_norm(pred_b_oof, w)
    best_alpha, best_sc = 0.5, -1e9
    for alpha in np.linspace(0.0, 1.0, 21):
        blend = _weighted_row_norm(alpha * a_n + (1.0 - alpha) * b_n, w)
        acc = weighted_spatial_acc_series(blend, tgt_oof, w)
        sc = float(np.sum(acc * sw))
        if sc > best_sc:
            best_sc, best_alpha = sc, float(alpha)
    return best_alpha
