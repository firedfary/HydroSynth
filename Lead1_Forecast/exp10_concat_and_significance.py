"""Round 10: Fair Matched Ocean-Concatenation Baseline (PhysConcatNet + Legacy_EOFcat32)
+ Full Pairwise Significance Matrix (Wilcoxon, Exact Sign Test, Year-Block Bootstrap for ACC & TCC)
+ Effective-DOF TCC Significance Masks + Monthly/Annual/Regional/ENSO Breakdowns for All Baselines.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, t as student_t, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "U_Net_model"))

from utils.paths import SubprojectPaths
from unetlite import UNetLite
from metrics_and_targets import (
    compute_area_weights,
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from audit_lead1_baseline import define_regions
from features_and_ocean import build_atm_features
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache
from exp05b_flagship_deep_cv import build_eof_grid, build_fold_tensors, set_seed
from exp07b_final_arch_verify_3fold import train_final_gpu
from exp08_final_confirmatory_4fold import compute_full_metric_block


class PhysConcatNet(nn.Module):
    """Strictly capacity- and budget-matched Ocean-Concatenation baseline for PhysFiLMNetFinal.

    Identical SmoothSpatialBasisMOS, Wide CNN + Wide EOF encoder, Compact Ocean encoder (with cond_drop),
    and Spatial-EOF basis, EXCEPT ocean embedding `oh` is concatenated with [h, season] before eof_head
    instead of FiLM multiplicative/additive modulation + oc_eof shortcut.
    """

    def __init__(
        self,
        wide_ch: int,
        wide_eof_dim: int,
        local_ch: int,
        eof_basis_grid: torch.Tensor,
        ocean_dim: int = 10,
        use_wide: bool = True,
        dropout: float = 0.45,
        cond_drop: float = 0.25,
    ):
        super().__init__()
        self.register_buffer("eof_basis", eof_basis_grid)
        K = eof_basis_grid.shape[0]
        self.use_wide = use_wide
        self.cond_drop = cond_drop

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
        if use_wide:
            self.wide_eof_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(wide_eof_dim, 16),
                nn.LayerNorm(16),
                nn.GELU(),
            )
            syn_dim = 32
        else:
            syn_dim = 16

        self.oc_enc = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(ocean_dim + 4, 10),
            nn.LayerNorm(10),
            nn.GELU(),
        )

        # Concatenation fusion at exact same bottleneck depth: [h(32), oh(10), season(4)] -> K
        self.eof_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(syn_dim + 10 + 4, K),
        )
        nn.init.zeros_(self.eof_head[-1].weight)
        nn.init.zeros_(self.eof_head[-1].bias)

    def mos_reg(self) -> torch.Tensor:
        t = self.w_mos
        lap = (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean() + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean()
        return 3.0 * lap + 2.0 * t.pow(2).mean() + 1.0 * self.b_mos.pow(2).mean()

    def forward(
        self,
        xw_4deg: torch.Tensor,
        xw_eof: torch.Tensor,
        xl_120: torch.Tensor,
        season: torch.Tensor,
        oc: torch.Tensor,
    ) -> torch.Tensor:
        Wf = F.interpolate(self.w_mos, size=(120, 140), mode="bilinear", align_corners=False)
        bf = F.interpolate(self.b_mos, size=(120, 140), mode="bilinear", align_corners=False)
        base = torch.sum(xl_120 * Wf, dim=1, keepdim=True) + bf

        xin = xw_4deg if self.use_wide else xw_4deg[:, :, 2:17, 10:27]
        h_cnn = self.atm_cnn(xin)
        h = torch.cat([h_cnn, self.wide_eof_proj(xw_eof)], dim=1) if self.use_wide else h_cnn

        oi = oc
        if self.training and self.cond_drop > 0:
            keep = (torch.rand(oi.shape[0], 1, device=oi.device) >= self.cond_drop).float()
            oi = oi * keep
        oh = self.oc_enc(torch.cat([oi, season], dim=1))

        coeffs = self.eof_head(torch.cat([h, oh, season], dim=1))
        syn = torch.einsum("bk,khw->bhw", coeffs, self.eof_basis)[:, None, :, :]
        return base + syn


def train_legacy_eofcat_fold(
    x_wide_10: np.ndarray,
    oc_feat: np.ndarray,
    y_frac_grid: np.ndarray,
    tr_m: np.ndarray,
    ev_m: np.ndarray,
    valid_mask: np.ndarray,
    device: torch.device,
    seeds=(42, 43, 44),
    epochs: int = 40,
):
    """Legacy 3.35M UNetLite32 + spatially broadcast 10 ocean indices concatenated as input channels."""
    from lead1_models import CHINA_X0, CHINA_X1, CHINA_Y0, CHINA_Y1

    xc = F.interpolate(
        torch.from_numpy(x_wide_10[:, :10, CHINA_Y0:CHINA_Y1, CHINA_X0:CHINA_X1]),
        size=(120, 140),
        mode="bilinear",
        align_corners=False,
    )
    oc_sp = torch.from_numpy(oc_feat)[:, :, None, None].expand(-1, -1, 120, 140)
    x_full = torch.cat([xc, oc_sp], dim=1)

    x_tr = x_full[tr_m].to(device)
    y_tr = torch.from_numpy(y_frac_grid[tr_m]).to(device)
    x_ev = x_full[ev_m].to(device)
    vm = torch.from_numpy(valid_mask[None, None, :, :]).to(device)

    preds = []
    N = len(x_tr)
    n_params = 0
    for seed in seeds:
        set_seed(seed)
        model = UNetLite(n_channels=x_full.shape[1], base_filters=32, dropout=0.1).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(N, device=device)
            for s in range(0, N - 8 + 1, 8):
                idx = perm[s : s + 8]
                opt.zero_grad(set_to_none=True)
                p = model(x_tr[idx])
                m = vm.expand_as(p)
                loss = F.mse_loss(p[m], y_tr[idx][m])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            out = []
            for s in range(0, len(x_ev), 16):
                out.append(model(x_ev[s : s + 16])[:, 0].cpu().numpy())
            preds.append(np.concatenate(out, axis=0))
    return np.mean(preds, axis=0), n_params


def full_pair_test(series_a: np.ndarray, series_b: np.ndarray, years: np.ndarray, n_boot: int = 2000, seed: int = 42):
    """Wilcoxon signed-rank + exact two-sided Sign test + year-block bootstrap 95% CI."""
    res = paired_significance(series_a, series_b, years, n_boot=n_boot, seed=seed)
    diff = np.asarray(series_a, dtype=np.float64) - np.asarray(series_b, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    wins = int(np.sum(nz > 0))
    n_nz = int(len(nz))
    sign_p = float(binomtest(wins, n_nz, 0.5, alternative="two-sided").pvalue) if n_nz > 0 else 1.0
    res["sign_wins"] = wins
    res["sign_n"] = n_nz
    res["sign_test_p"] = sign_p
    return res


def tcc_block_bootstrap(pred_a: np.ndarray, pred_b: np.ndarray, obs: np.ndarray, years: np.ndarray, w: np.ndarray, n_boot: int = 1000, seed: int = 42):
    """Year-block bootstrap for mean gridwise TCC of A, B, and (A - B)."""
    _, tcc_a, _ = gridwise_tcc(pred_a, obs, w)
    _, tcc_b, _ = gridwise_tcc(pred_b, obs, w)
    uniq_y = np.unique(years)
    year_idx = [np.where(years == y)[0] for y in uniq_y]
    n_y = len(uniq_y)
    rng = np.random.default_rng(seed)
    da, db, ddiff = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(0, n_y, size=n_y)
        idx = np.concatenate([year_idx[c] for c in chosen])
        _, ta, _ = gridwise_tcc(pred_a[idx], obs[idx], w)
        _, tb, _ = gridwise_tcc(pred_b[idx], obs[idx], w)
        da[b], db[b], ddiff[b] = ta, tb, ta - tb
    return {
        "tcc_a": float(tcc_a),
        "tcc_a_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "tcc_b": float(tcc_b),
        "tcc_b_ci": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
        "diff": float(tcc_a - tcc_b),
        "diff_ci": [float(np.percentile(ddiff, 2.5)), float(np.percentile(ddiff, 97.5))],
        "boot_p_one_sided": float(np.mean(ddiff <= 0.0)),
    }


def tcc_effective_dof_sig(pred: np.ndarray, obs: np.ndarray, w: np.ndarray, alpha: float = 0.05):
    """Gridwise TCC + effective-DOF significance mask accounting for lag-1 temporal autocorrelation."""
    r, mean_r, _ = gridwise_tcc(pred, obs, w)
    T = pred.shape[0]
    pa = pred - pred.mean(axis=0, keepdims=True)
    oa = obs - obs.mean(axis=0, keepdims=True)
    r1_p = np.sum(pa[1:] * pa[:-1], axis=0) / np.maximum(np.sum(pa ** 2, axis=0), 1e-12)
    r1_o = np.sum(oa[1:] * oa[:-1], axis=0) / np.maximum(np.sum(oa ** 2, axis=0), 1e-12)
    prod = np.clip(r1_p * r1_o, -0.8, 0.8)
    n_eff = np.clip(T * (1.0 - prod) / (1.0 + prod), 5.0, float(T))
    dof = np.maximum(n_eff - 2.0, 2.0)
    t_stat = np.abs(r) * np.sqrt(dof / np.maximum(1.0 - r ** 2, 1e-8))
    t_crit = student_t.ppf(1.0 - alpha / 2.0, dof)
    sig_pos = (r > 0) & (t_stat > t_crit)
    sig_any = t_stat > t_crit
    return r, mean_r, float(np.sum(w * sig_pos) * 100.0), sig_pos, sig_any


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== ROUND 10: MATCHED CONCAT BASELINE + SIGNIFICANCE MATRIX on {device} ===", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    conf_dir = paths.get_exp_dir("final_confirmatory_4fold")
    exp_dir = paths.get_exp_dir("exp10_concat_and_significance")

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(manifest["dates"])
    months = np.asarray(dates.month)

    obs_mm = np.load(raw_dir / "obs_mm.npy")
    seas5_mm = np.load(raw_dir / "seas5_tp_mm.npy")
    atm_l1 = np.load(raw_dir / "atm_l1.npy")
    atm_l0 = np.load(raw_dir / "atm_l0.npy")
    atm_l2 = ensure_atm_l2_cache(raw_dir, dates)
    fcst_sst_l1 = np.load(raw_dir / "fcst_sst_l1.npy")
    fcst_sst_l0 = np.load(raw_dir / "fcst_sst_l0.npy")
    ersst_lags = np.load(raw_dir / "ersst_lags.npy")
    ersst_lats = np.load(raw_dir / "ersst_lats.npy")
    ersst_lons = np.load(raw_dir / "ersst_lons.npy")
    valid_mask = np.load(raw_dir / "valid_mask.npy")
    china_lats = np.load(raw_dir / "china_lats.npy")
    china_lons = np.load(raw_dir / "china_lons.npy")

    w = compute_area_weights(china_lats, valid_mask)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    obs_v = obs_mm[:, valid_mask]
    seas5_v = seas5_mm[:, valid_mask]

    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
        ("F4_2023_2024_BLIND", "2022-12-01", "2023-01-01", "2024-09-01"),
    ]

    warm_loc_ids = [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16]
    cold_loc_ids = [0, 1, 2, 3, 4, 5, 6, 13, 15, 16]
    seeds = (42, 43, 44, 45, 46)

    new_keys = ["Legacy_EOFcat32_frac", "Phys_OceanConcat_sqstd", "Phys_OceanConcat_DualTarget"]
    oof = {k: {"z": [], "mm": [], "abs": [], "spi": [], "frac": []} for k in new_keys}
    obs_store = {"z": [], "mm": [], "abs": [], "spi": [], "frac": [], "clim_mm": [], "seas_mm": [], "m": [], "y": [], "fold": [], "nino34_fcst": [], "nino34_obs": []}
    pcounts = {}

    for fi, (fname, tr_end, ev_start, ev_end) in enumerate(folds):
        tf0 = time.time()
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        m_ev = months[ev_m]

        pack = build_fold_tensors(
            obs_mm, seas5_mm, atm_l1, atm_l0, atm_l2, fcst_sst_l1, fcst_sst_l0,
            ersst_lags, ersst_lats, ersst_lons, valid_mask, dates, months, tr_m,
        )
        tf_o = pack["tf_o"]

        xw_4deg = F.avg_pool2d(torch.from_numpy(pack["x_wide"]), kernel_size=4, stride=4).numpy()
        xe_wide = pack["X_wide_lp"].astype(np.float32)
        xl_full = pack["x_local_120"]
        oc_feat = pack["ocean_idx"]
        seas = pack["season"]

        y_sqstd_g = pack["y_sqstd_grid"]
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g = np.zeros_like(y_sqstd_g)
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale

        # 1. Legacy_EOFcat32_frac
        y_frac_v = np.clip(tf_o.to_frac_anom(obs_v, months), -1.0, 10.0).astype(np.float32)
        y_frac_g = np.zeros((len(dates), 1, 120, 140), dtype=np.float32)
        y_frac_g[:, 0, valid_mask] = y_frac_v
        atm10_std = build_atm_features(atm_l1, atm_l0, months, tr_m, detrend=False)["anom_l1"]
        p_ecat_frac, n_ecat = train_legacy_eofcat_fold(atm10_std, oc_feat, y_frac_g, tr_m, ev_m, valid_mask, device, seeds=(42, 43, 44), epochs=40)
        p_ecat_mm = np.maximum(tf_o.clim_mm[m_ev - 1] * (1.0 + p_ecat_frac[:, valid_mask]), 0.0)
        pcounts["Legacy_EOFcat32_frac"] = n_ecat

        # 2. Matched PhysConcatNet (identical budget, capacity, Warm/Cold split, seeds 42..46)
        def run_concat_wc(is_sqanom: bool = False):
            out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
            n_p = 0
            target_g = y_sqanom_g if is_sqanom else y_sqstd_g
            target_raw = (pack["y_sqanom"] / sqanom_scale) if is_sqanom else pack["y_sqstd"]
            regime_specs = [
                ([4, 5, 6, 7, 8, 9], warm_loc_ids, 0.8, 1.5, 2.0, 1.2),
                ([10, 11, 12, 1, 2, 3], cold_loc_ids, 1.5, 4.5, 5.0, 2.0),
            ]
            for s_months, l_ids, wd_b, wd_w, wd_o, reg_w in regime_specs:
                s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
                s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
                s_ev_l = np.isin(m_ev, s_months)
                if len(s_ev_g) == 0:
                    continue
                eof_s = build_eof_grid(target_raw[s_tr], valid_mask, k=16)
                xl_sub = xl_full[:, l_ids]
                ps, n_p = train_final_gpu(
                    lambda: PhysConcatNet(
                        xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s,
                        ocean_dim=oc_feat.shape[1], use_wide=True, dropout=0.45, cond_drop=0.25,
                    ),
                    xw_4deg[s_tr], xe_wide[s_tr], xl_sub[s_tr], seas[s_tr], oc_feat[s_tr], target_g[s_tr],
                    xw_4deg[s_ev_g], xe_wide[s_ev_g], xl_sub[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g],
                    w_flat_t, valid_flat_t, device,
                    seeds=seeds, epochs=40, batch_size=24, lr=1.0e-3,
                    wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
                )
                out[s_ev_l] = ps
            v = out[:, valid_mask]
            if is_sqanom:
                v_sa = v * sqanom_scale
                return v_sa / tf_o.std_sqrt[m_ev - 1], tf_o.from_sqrt_anom(v_sa, m_ev), n_p
            return v, tf_o.from_sqrt_std(v, m_ev), n_p

        z_c_std, mm_c_std, n_pc = run_concat_wc(False)
        z_c_sa, mm_c_sa, _ = run_concat_wc(True)
        z_c_dual = 0.50 * z_c_std + 0.50 * z_c_sa
        mm_c_dual = 0.50 * mm_c_std + 0.50 * mm_c_sa
        pcounts["Phys_OceanConcat_sqstd"] = n_pc
        pcounts["Phys_OceanConcat_DualTarget"] = n_pc

        fz = {
            "Legacy_EOFcat32_frac": tf_o.to_sqrt_std(p_ecat_mm, m_ev),
            "Phys_OceanConcat_sqstd": z_c_std,
            "Phys_OceanConcat_DualTarget": z_c_dual,
        }
        fmm = {
            "Legacy_EOFcat32_frac": p_ecat_mm,
            "Phys_OceanConcat_sqstd": mm_c_std,
            "Phys_OceanConcat_DualTarget": mm_c_dual,
        }
        for k in new_keys:
            oof[k]["z"].append(fz[k])
            oof[k]["mm"].append(fmm[k])
            oof[k]["abs"].append(tf_o.to_abs_anom(fmm[k], m_ev))
            oof[k]["spi"].append(tf_o.to_spi(fmm[k], m_ev))
            oof[k]["frac"].append(tf_o.to_frac_anom(fmm[k], m_ev))

        obs_store["z"].append(pack["y_sqstd"][ev_m])
        obs_store["mm"].append(obs_v[ev_m])
        obs_store["abs"].append(tf_o.to_abs_anom(obs_v[ev_m], m_ev))
        obs_store["spi"].append(tf_o.to_spi(obs_v[ev_m], m_ev))
        obs_store["frac"].append(tf_o.to_frac_anom(obs_v[ev_m], m_ev))
        obs_store["clim_mm"].append(tf_o.clim_mm[m_ev - 1])
        obs_store["seas_mm"].append(seas5_v[ev_m])
        obs_store["m"].append(m_ev)
        obs_store["y"].append(dates[ev_m].year.values)
        obs_store["fold"].append(np.full(len(m_ev), fi, dtype=np.int32))
        obs_store["nino34_fcst"].append(oc_feat[ev_m, 1])

        # Also compute unstandardized ERSST Nino3.4 anomaly (deg C) for ENSO phase counts
        from features_and_ocean import _box_mean, deseasonalize_field
        s_m2 = deseasonalize_field(ersst_lags[:, 5], months, tr_m, detrend=False, standardize=False)
        n34_degc = _box_mean(s_m2, ersst_lats, ersst_lons, -5, 5, 190, 240)
        obs_store["nino34_obs"].append(n34_degc[ev_m])
        print(f"  Fold {fname} done in {time.time() - tf0:.1f}s", flush=True)

    # Load saved predictions from exp08
    conf_npz = np.load(conf_dir / "confirmatory_4fold_predictions.npz")
    conf_rep = json.loads((conf_dir / "confirmatory_4fold_report.json").read_text(encoding="utf-8"))

    obs_cat = {k: np.concatenate(v, axis=0) for k, v in obs_store.items()}
    new_cat = {m: {k: np.concatenate(v, axis=0) for k, v in d.items()} for m, d in oof.items()}

    # Assemble unified dictionary for all models (z and mm)
    all_models = [
        "raw_seas5", "bc_seas5", "qm_seas5",
        "Legacy_UNet32_frac", "Legacy_EOFcat32_frac",
        "PureDL_WideEOF_OceanFiLM", "PhysFiLM_NoOcean",
        "Phys_OceanConcat_sqstd", "Phys_OceanConcat_DualTarget",
        "PhysFiLM_Full_sqstd", "PhysFiLM_DualTarget",
        "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid",
    ]
    z_all = {k: conf_npz[f"z_{k}"] for k in all_models if k not in new_keys}
    mm_all = {k: conf_npz[f"mm_{k}"] for k in all_models if k not in new_keys}
    for k in new_keys:
        z_all[k] = new_cat[k]["z"]
        mm_all[k] = new_cat[k]["mm"]

    # Compute full metrics for new models on all windows
    windows = {
        "full_4fold_128m_2014_2024": np.ones(len(obs_cat["m"]), dtype=bool),
        "hindcast_3fold_107m_2014_2022": obs_cat["fold"] <= 2,
        "lanina_fold3_36m_2020_2022": obs_cat["fold"] == 2,
        "blind_test_21m_2023_2024": obs_cat["fold"] == 3,
    }

    # Precompute per-month ACC_z, ACC_abs, MSE_mm series for all models (128m)
    # Note: for abs/spi/frac on existing models we reconstruct via full_record? Wait: we must use per-fold tf_o!
    # We already saved all metrics in conf_rep for existing models on full_4fold/blind_test/lanina_fold3;
    # for z and mm we have exact arrays across all 128m!
    acc_z_series = {k: weighted_spatial_acc_series(z_all[k], obs_cat["z"], w) for k in all_models}
    mse_mm_series = {k: np.sum(w[None, :] * (mm_all[k] - obs_cat["mm"]) ** 2, axis=1) for k in all_models}

    report = {
        "params": {**conf_rep["params"], **pcounts},
        "new_model_windows": {},
        "pairwise_significance_128m": {},
        "tcc_bootstrap_128m": {},
        "tcc_sig_pct_neff": {},
        "monthly_acc_128m": {},
        "annual_acc_128m": {},
        "regional_128m_all": {},
        "enso_blind_21m_counts": {},
    }

    for wname, wmask in windows.items():
        wres = {}
        ref_az = acc_z_series["raw_seas5"][wmask]
        ref_mse = mse_mm_series["raw_seas5"][wmask]
        for k in new_keys:
            blk, _, _, _ = compute_full_metric_block(
                new_cat[k]["z"][wmask], new_cat[k]["mm"][wmask],
                new_cat[k]["abs"][wmask], new_cat[k]["spi"][wmask], new_cat[k]["frac"][wmask],
                obs_cat["z"][wmask], obs_cat["mm"][wmask], obs_cat["abs"][wmask], obs_cat["spi"][wmask], obs_cat["frac"][wmask],
                obs_cat["clim_mm"][wmask], obs_cat["seas_mm"][wmask], obs_cat["m"][wmask], obs_cat["y"][wmask], w,
                ref_acc_z_s=ref_az, ref_mse_mm_s=ref_mse,
            )
            wres[k] = blk
            print(f"[{wname}] {k:28s} | dACC={blk['dACC_sq']:.4f} p={blk['sig_dACC_vs_seas5']['wilcoxon_p']:.4f} | dTCC={blk['dTCC_sq']:.4f} | RMSE={blk['rmse_mm']:.2f} MSESS={blk['msess_mm_vs_clim']:+.4f}", flush=True)
        report["new_model_windows"][wname] = wres

    # Pairwise significance tests across 128m OOS
    pairs = [
        ("Flagship_DeepPhys_Hybrid", "raw_seas5"),
        ("Flagship_DeepPhys_Hybrid", "bc_seas5"),
        ("Flagship_DeepPhys_Hybrid", "Legacy_UNet32_frac"),
        ("Flagship_DeepPhys_Hybrid", "Legacy_EOFcat32_frac"),
        ("Flagship_DeepPhys_Hybrid", "PhysFiLM_NoOcean"),
        ("Flagship_DeepPhys_Hybrid", "Phys_OceanConcat_DualTarget"),
        ("PhysFiLM_DualTarget", "raw_seas5"),
        ("PhysFiLM_DualTarget", "PhysFiLM_NoOcean"),
        ("PhysFiLM_DualTarget", "Phys_OceanConcat_DualTarget"),
        ("PhysFiLM_Full_sqstd", "raw_seas5"),
        ("PhysFiLM_Full_sqstd", "PhysFiLM_NoOcean"),
        ("PhysFiLM_Full_sqstd", "Phys_OceanConcat_sqstd"),
        ("PhysFiLM_NoOcean", "raw_seas5"),
        ("Phys_OceanConcat_DualTarget", "raw_seas5"),
        ("Phys_OceanConcat_sqstd", "raw_seas5"),
    ]
    print("\n=== PAIRWISE SIGNIFICANCE (128m OOS) ===", flush=True)
    for a, b in pairs:
        pkey = f"{a}__vs__{b}"
        s_acc = full_pair_test(acc_z_series[a], acc_z_series[b], obs_cat["y"])
        s_mse = full_pair_test(mse_mm_series[b], mse_mm_series[a], obs_cat["y"])  # positive = A has lower MSE
        report["pairwise_significance_128m"][pkey] = {"dACC": s_acc, "MSE_reduction": s_mse}
        print(
            f"  {a:27s} vs {b:27s} | diff={s_acc['mean_diff']:+.4f} win={s_acc['win_rate_pct']:5.1f}% "
            f"wilcoxon_p={s_acc['wilcoxon_p']:.4f} sign_p={s_acc['sign_test_p']:.4f} 95%CI=[{s_acc['boot_ci_lo']:+.4f}, {s_acc['boot_ci_hi']:+.4f}]",
            flush=True,
        )

    # TCC block bootstrap CIs & Neff significance percentages
    for a, b in [
        ("Flagship_DeepPhys_Hybrid", "raw_seas5"),
        ("Flagship_DeepPhys_Hybrid", "PhysFiLM_NoOcean"),
        ("Flagship_DeepPhys_Hybrid", "Phys_OceanConcat_DualTarget"),
        ("PhysFiLM_DualTarget", "raw_seas5"),
        ("PhysFiLM_DualTarget", "Phys_OceanConcat_DualTarget"),
        ("PhysFiLM_Full_sqstd", "Phys_OceanConcat_sqstd"),
    ]:
        tb = tcc_block_bootstrap(z_all[a], z_all[b], obs_cat["z"], obs_cat["y"], w, n_boot=1000)
        report["tcc_bootstrap_128m"][f"{a}__vs__{b}"] = tb
        print(f"  TCC boot {a:25s} vs {b:25s}: {tb['tcc_a']:.4f} {tb['tcc_a_ci']} vs {tb['tcc_b']:.4f} (diff={tb['diff']:+.4f}, CI={tb['diff_ci']})", flush=True)

    tcc_grids = {}
    tcc_sig_masks = {}
    for k in ("raw_seas5", "Legacy_UNet32_frac", "PhysFiLM_NoOcean", "Phys_OceanConcat_DualTarget", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"):
        r, mr, spct, spos, sany = tcc_effective_dof_sig(z_all[k], obs_cat["z"], w)
        report["tcc_sig_pct_neff"][k] = {"mean_tcc": mr, "sig_pos_area_pct": spct}
        tcc_grids[k] = r.astype(np.float32)
        tcc_sig_masks[k] = spos

    # Monthly (1..12) and Annual (2014..2024) ACC for all key models
    key_comp = ["raw_seas5", "bc_seas5", "Legacy_UNet32_frac", "PhysFiLM_NoOcean", "Phys_OceanConcat_DualTarget", "PhysFiLM_DualTarget", "Analytical_PhysMOS", "Flagship_DeepPhys_Hybrid"]
    for m in range(1, 13):
        mmask = obs_cat["m"] == m
        report["monthly_acc_128m"][str(m)] = {k: float(np.mean(acc_z_series[k][mmask])) for k in key_comp}
    for yr in sorted(np.unique(obs_cat["y"])):
        ymask = obs_cat["y"] == yr
        report["annual_acc_128m"][str(int(yr))] = {k: float(np.mean(acc_z_series[k][ymask])) for k in key_comp}

    # Regional breakdown including NoOcean & Concat
    regions = define_regions(china_lats, china_lons, valid_mask)
    for rname, rmask in regions.items():
        rw = w[rmask] / w[rmask].sum()
        row = {}
        for k in key_comp:
            pz_r = z_all[k][:, rmask]
            oz_r = obs_cat["z"][:, rmask]
            pm_r = mm_all[k][:, rmask]
            om_r = obs_cat["mm"][:, rmask]
            _, r_tcc, _ = gridwise_tcc(pz_r, oz_r, rw)
            row[k] = {
                "dACC": float(np.mean(weighted_spatial_acc_series(pz_r, oz_r, rw))),
                "dTCC": float(r_tcc),
                "RMSE_mm": float(np.sqrt(np.mean(np.sum(rw[None, :] * (pm_r - om_r) ** 2, axis=1)))),
            }
        report["regional_128m_all"][rname] = row

    # ENSO counts in 2023-2024 blind test (both standardized fcst index and degC ERSST Nino3.4)
    bmask = obs_cat["fold"] == 3
    n34_deg = obs_cat["nino34_obs"][bmask]
    n34_std = obs_cat["nino34_fcst"][bmask]
    report["enso_blind_21m_counts"] = {
        "n_months": int(bmask.sum()),
        "ersst_degC_05": {
            "El_Nino": int(np.sum(n34_deg >= 0.5)),
            "La_Nina": int(np.sum(n34_deg <= -0.5)),
            "Neutral": int(np.sum((n34_deg > -0.5) & (n34_deg < 0.5))),
        },
        "fcst_std_05": {
            "El_Nino": int(np.sum(n34_std >= 0.5)),
            "La_Nina": int(np.sum(n34_std <= -0.5)),
            "Neutral": int(np.sum((n34_std > -0.5) & (n34_std < 0.5))),
        },
    }
    print("\nBlind 21m (2023-2024.09) ENSO counts:", report["enso_blind_21m_counts"], flush=True)

    (exp_dir / "exp10_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        exp_dir / "exp10_predictions.npz",
        months=obs_cat["m"], years=obs_cat["y"], folds=obs_cat["fold"],
        valid_mask=valid_mask, china_lats=china_lats, china_lons=china_lons,
        obs_z=obs_cat["z"].astype(np.float32), obs_mm=obs_cat["mm"].astype(np.float32),
        **{f"z_{k}": z_all[k].astype(np.float32) for k in new_keys},
        **{f"mm_{k}": mm_all[k].astype(np.float32) for k in new_keys},
        **{f"tcc_{k}": v for k, v in tcc_grids.items()},
        **{f"tcc_sig_{k}": v for k, v in tcc_sig_masks.items()},
    )
    print(f"\nEXP10 COMPLETE in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
