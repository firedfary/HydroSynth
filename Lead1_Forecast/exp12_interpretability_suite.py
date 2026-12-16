"""Round 12: Rigorous Lead-1 Model Interpretability Suite with Symmetric Ablation & Shuffled-Ocean Controls.

Directly addresses Reviewer #2 Comment (6) and Manuscript Section 5:
  1. Trains & evaluates across all 4 OOS folds (128m, 5 seeds/fold, Warm/Cold split):
       - Phys_NoOcean (Atmosphere-only Baseline)
       - Phys_Concat (Capacity-matched Ocean-Concatenation)
       - Phys_FiLM (Proposed Ocean-FiLM)
       - Phys_FiLM_ShuffledTrain (True Causal Control: Ocean indices shuffled during training!)
  2. Symmetric Ablation (Zero Ocean vs Zero Atmosphere) for BOTH Phys_Concat and Phys_FiLM:
       - Quantitative 128m OOS & Warm MJJAS metrics (dACC, dTCC, RMSE, MSESS)
       - Spatial Input-Gradient Attribution Maps over China (120x140) for all 6 symmetric conditions
  3. FiLM Modulation Manifold (PCA of gamma, beta) & Channel-wise Correlations with 10 Ocean/dSST Predictors
       - Compared against BOTH 1,000-trial Cross-Month Permutation Null AND Shuffled-Ocean-Trained Control
       - Includes modulation amplitude (RMS of gamma/beta/oc_eof) proving non-collapse only under real ocean signal!
  4. Global/Indo-Pacific SST & 500 hPa Height Teleconnection Sensitivity Maps (Warm AMJJAS & Cold ONDJFM)
       - Including Shuffled-Ocean-Trained Control sensitivity map!
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.paths import SubprojectPaths
from metrics_and_targets import (
    compute_area_weights,
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from features_and_ocean import deseasonalize_field
from exp05a_seasonal_and_temporal_filter import ensure_atm_l2_cache
from exp05b_flagship_deep_cv import CANONICAL_OCEAN_10, build_eof_grid, build_fold_tensors, set_seed
from exp07b_final_arch_verify_3fold import PhysFiLMNetFinal
from exp10_concat_and_significance import PhysConcatNet


def train_and_return_models(
    model_fn,
    xw_tr, xe_tr, xl_tr, s_tr, oc_tr, y_tr,
    w_flat_t, valid_flat_t, device,
    seeds=(42, 43, 44, 45, 46),
    epochs=40, batch_size=24, lr=1.0e-3, wd_base=0.8, wd_wide=1.5, wd_ocean=2.0,
    noise_std=0.22, mixup_prob=0.35, reg_weight=1.2,
    shuffle_ocean_train: bool = False,
):
    """Train 5-seed EMA ensemble and return list of trained EMA models on CPU."""
    xw_t = torch.from_numpy(xw_tr).to(device)
    xe_t = torch.from_numpy(xe_tr).to(device)
    xl_t = torch.from_numpy(xl_tr).to(device)
    s_t = torch.from_numpy(s_tr).to(device)
    oc_t = torch.from_numpy(oc_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)

    N = len(xw_t)
    bs = min(batch_size, max(8, N // 4))
    trained_emas = []

    for seed in seeds:
        set_seed(seed)
        if shuffle_ocean_train:
            rng = np.random.default_rng(seed + 999)
            oc_use = oc_t[torch.from_numpy(rng.permutation(N)).to(device)]
        else:
            oc_use = oc_t

        model = model_fn().to(device)
        ema = copy.deepcopy(model).to(device)
        ema_decay = 0.94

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
                idx = perm_all[start : start + bs]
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
        trained_emas.append(ema.cpu())
    return trained_emas


@torch.no_grad()
def predict_ensemble(models, xw, xe, xl, s, oc, device):
    xw_t = torch.from_numpy(xw).to(device)
    xe_t = torch.from_numpy(xe).to(device)
    xl_t = torch.from_numpy(xl).to(device)
    s_t = torch.from_numpy(s).to(device)
    oc_t = torch.from_numpy(oc).to(device)
    preds = []
    for m in models:
        m_dev = m.to(device)
        preds.append(m_dev(xw_t, xe_t, xl_t, s_t, oc_t)[:, 0].cpu().numpy())
        m.cpu()
    return np.mean(preds, axis=0)


@torch.no_grad()
def extract_film_params(models, s, oc, device):
    """Extract ensemble-mean FiLM gamma_eff (B, 32), beta_eff (B, 32), and oc_eof (B, 16)."""
    s_t = torch.from_numpy(s).to(device)
    oc_t = torch.from_numpy(oc).to(device)
    gs, bs, eofs = [], [], []
    for m in models:
        m_dev = m.to(device)
        oh = m_dev.oc_enc(torch.cat([oc_t, s_t], dim=1))
        g_raw, b_raw = m_dev.oc_film(oh).chunk(2, dim=1)
        gs.append((0.4 * torch.tanh(g_raw)).cpu().numpy())
        bs.append((0.4 * torch.tanh(b_raw)).cpu().numpy())
        eofs.append(m_dev.oc_eof(oh).cpu().numpy())
        m.cpu()
    return np.mean(gs, axis=0), np.mean(bs, axis=0), np.mean(eofs, axis=0)


def compute_spatial_saliency(models, xw, xe, xl, s, oc, valid_mask_t, w_flat_t, device):
    """Compute Input-Gradient Attribution Map over China (120, 140) using sum of |d(energy)/d(x_local)|
    and |d(energy)/d(wide_china)| mapped to China grid, representing where the model relies on regional inputs."""
    xw_t = torch.from_numpy(xw).to(device).requires_grad_(True)
    xe_t = torch.from_numpy(xe).to(device).requires_grad_(True)
    xl_t = torch.from_numpy(xl).to(device).requires_grad_(True)
    s_t = torch.from_numpy(s).to(device)
    oc_t = torch.from_numpy(oc).to(device)

    sal_maps = []
    for m in models:
        m_dev = m.to(device)
        m_dev.zero_grad(set_to_none=True)
        if xw_t.grad is not None:
            xw_t.grad.zero_()
        if xl_t.grad is not None:
            xl_t.grad.zero_()
        pred = m_dev(xw_t, xe_t, xl_t, s_t, oc_t)[:, 0]  # (B, 120, 140)
        # Area-weighted L2 energy over valid China land points
        pf = pred.reshape(pred.shape[0], -1)[:, valid_mask_t]
        obj = torch.sum(w_flat_t[None, :] * (pf ** 2))
        obj.backward()
        # Local spatial attribution (sum abs grad * |input| across local channels -> Grad*Input!)
        g_loc = (xl_t.grad.detach() * xl_t.detach()).abs().sum(dim=1).mean(dim=0)  # (120, 140)
        # Wide China-interior attribution upsampled to (120, 140)
        g_wide_china = (xw_t.grad[:, :, 2:17, 10:28].detach() * xw_t[:, :, 2:17, 10:28].detach()).abs().sum(dim=1, keepdim=True)
        g_wide_120 = F.interpolate(g_wide_china, size=(120, 140), mode="bilinear", align_corners=False)[0, 0] if g_wide_china.shape[0] == 1 else F.interpolate(g_wide_china, size=(120, 140), mode="bilinear", align_corners=False)[:, 0].mean(dim=0)
        sal_maps.append((g_loc + g_wide_120).cpu().numpy())
        m.cpu()
    return np.mean(sal_maps, axis=0)


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== ROUND 12: INTERPRETABILITY SUITE + SYMMETRIC ABLATION + SHUFFLED CONTROL on {device} ===", flush=True)

    paths = SubprojectPaths(__file__).ensure_dirs()
    raw_dir = paths.cache_dir / "lead1_raw_v1"
    exp_dir = paths.get_exp_dir("exp12_interpretability_suite")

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

    folds = [
        ("F1_2014_2016", "2013-12-01", "2014-01-01", "2016-12-01"),
        ("F2_2017_2019", "2016-12-01", "2017-01-01", "2019-12-01"),
        ("F3_2020_2022", "2019-12-01", "2020-01-01", "2022-12-01"),
        ("F4_2023_2024_BLIND", "2022-12-01", "2023-01-01", "2024-09-01"),
    ]
    warm_loc_ids = [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16]
    cold_loc_ids = [0, 1, 2, 3, 4, 5, 6, 13, 15, 16]
    seeds = (42, 43, 44, 45, 46)

    sym_keys = [
        "NoOcean_Baseline",
        "Concat_ZeroOcean",
        "Concat_ZeroAtm",
        "Concat_Full",
        "FiLM_ZeroOcean",
        "FiLM_ZeroAtm",
        "FiLM_Full",
        "FiLM_ShuffledTrain",
        "FiLM_ShuffledEval",
    ]
    oof_z = {k: [] for k in sym_keys}
    oof_mm = {k: [] for k in sym_keys}
    sal_accum = {k: [] for k in ("NoOcean_Baseline", "Concat_ZeroOcean", "Concat_ZeroAtm", "FiLM_ZeroOcean", "FiLM_ZeroAtm", "FiLM_Full")}

    film_records = {"warm": {"gamma": [], "beta": [], "oc_eof": [], "oc_idx": [], "dates_idx": []},
                    "cold": {"gamma": [], "beta": [], "oc_eof": [], "oc_idx": [], "dates_idx": []}}
    shuf_records = {"warm": {"gamma": [], "beta": [], "oc_eof": []},
                    "cold": {"gamma": [], "beta": [], "oc_eof": []}}

    oof_obs_z, oof_obs_mm, oof_clim_mm, oof_m, oof_y, oof_ev_idx = [], [], [], [], [], []

    for fname, tr_end, ev_start, ev_end in folds:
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
        y_g = pack["y_sqstd_grid"]

        fold_out = {k: np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32) for k in sym_keys}

        regime_specs = [
            ("warm", [4, 5, 6, 7, 8, 9], warm_loc_ids, 0.8, 1.5, 2.0, 1.2),
            ("cold", [10, 11, 12, 1, 2, 3], cold_loc_ids, 1.5, 4.5, 5.0, 2.0),
        ]
        for rname, s_months, l_ids, wd_b, wd_w, wd_o, reg_w in regime_specs:
            s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
            s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
            s_ev_l = np.isin(m_ev, s_months)
            if len(s_ev_g) == 0:
                continue

            eof_s = build_eof_grid(pack["y_sqstd"][s_tr], valid_mask, k=16)
            xl_sub = xl_full[:, l_ids]

            def _train(fn, shuf=False):
                return train_and_return_models(
                    fn, xw_4deg[s_tr], xe_wide[s_tr], xl_sub[s_tr], seas[s_tr], oc_feat[s_tr], y_g[s_tr],
                    w_flat_t, valid_flat_t, device, seeds=seeds, epochs=40, batch_size=24, lr=1.0e-3,
                    wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
                    shuffle_ocean_train=shuf,
                )

            m_nooc = _train(lambda: PhysFiLMNetFinal(xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1], use_wide=True, use_ocean_film=False, use_mos=True, dropout=0.45, cond_drop=0.25))
            m_cat = _train(lambda: PhysConcatNet(xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1], use_wide=True, dropout=0.45, cond_drop=0.25))
            m_film = _train(lambda: PhysFiLMNetFinal(xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1], use_wide=True, use_ocean_film=True, use_mos=True, dropout=0.45, cond_drop=0.25))
            m_shuf = _train(lambda: PhysFiLMNetFinal(xw_4deg.shape[1], xe_wide.shape[1], len(l_ids), eof_s, ocean_dim=oc_feat.shape[1], use_wide=True, use_ocean_film=True, use_mos=True, dropout=0.45, cond_drop=0.25), shuf=True)

            xw_ev, xe_ev, xl_ev, s_ev, oc_ev = xw_4deg[s_ev_g], xe_wide[s_ev_g], xl_sub[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g]
            z_xw, z_xe, z_xl, z_oc = np.zeros_like(xw_ev), np.zeros_like(xe_ev), np.zeros_like(xl_ev), np.zeros_like(oc_ev)

            rng_ev = np.random.default_rng(1234 + len(s_ev_g))
            oc_ev_shuf = oc_ev[rng_ev.permutation(len(oc_ev))]

            fold_out["NoOcean_Baseline"][s_ev_l] = predict_ensemble(m_nooc, xw_ev, xe_ev, xl_ev, s_ev, oc_ev, device)
            fold_out["Concat_ZeroOcean"][s_ev_l] = predict_ensemble(m_cat, xw_ev, xe_ev, xl_ev, s_ev, z_oc, device)
            fold_out["Concat_ZeroAtm"][s_ev_l] = predict_ensemble(m_cat, z_xw, z_xe, z_xl, s_ev, oc_ev, device)
            fold_out["Concat_Full"][s_ev_l] = predict_ensemble(m_cat, xw_ev, xe_ev, xl_ev, s_ev, oc_ev, device)
            fold_out["FiLM_ZeroOcean"][s_ev_l] = predict_ensemble(m_film, xw_ev, xe_ev, xl_ev, s_ev, z_oc, device)
            fold_out["FiLM_ZeroAtm"][s_ev_l] = predict_ensemble(m_film, z_xw, z_xe, z_xl, s_ev, oc_ev, device)
            fold_out["FiLM_Full"][s_ev_l] = predict_ensemble(m_film, xw_ev, xe_ev, xl_ev, s_ev, oc_ev, device)
            fold_out["FiLM_ShuffledTrain"][s_ev_l] = predict_ensemble(m_shuf, xw_ev, xe_ev, xl_ev, s_ev, oc_ev, device)
            fold_out["FiLM_ShuffledEval"][s_ev_l] = predict_ensemble(m_film, xw_ev, xe_ev, xl_ev, s_ev, oc_ev_shuf, device)

            # Symmetric spatial attribution (compute on Warm monsoon + all OOS)
            n_w = float(len(s_ev_g))
            sal_accum["NoOcean_Baseline"].append((n_w, compute_spatial_saliency(m_nooc, xw_ev, xe_ev, xl_ev, s_ev, oc_ev, valid_flat_t, w_flat_t, device)))
            sal_accum["Concat_ZeroOcean"].append((n_w, compute_spatial_saliency(m_cat, xw_ev, xe_ev, xl_ev, s_ev, z_oc, valid_flat_t, w_flat_t, device)))
            sal_accum["Concat_ZeroAtm"].append((n_w, compute_spatial_saliency(m_cat, z_xw, z_xe, z_xl, s_ev, oc_ev, valid_flat_t, w_flat_t, device)))
            sal_accum["FiLM_ZeroOcean"].append((n_w, compute_spatial_saliency(m_film, xw_ev, xe_ev, xl_ev, s_ev, z_oc, valid_flat_t, w_flat_t, device)))
            sal_accum["FiLM_ZeroAtm"].append((n_w, compute_spatial_saliency(m_film, z_xw, z_xe, z_xl, s_ev, oc_ev, valid_flat_t, w_flat_t, device)))
            sal_accum["FiLM_Full"].append((n_w, compute_spatial_saliency(m_film, xw_ev, xe_ev, xl_ev, s_ev, oc_ev, valid_flat_t, w_flat_t, device)))

            # Extract FiLM modulation parameters (real vs shuffled-train control)
            g_r, b_r, e_r = extract_film_params(m_film, s_ev, oc_ev, device)
            g_s, b_s, e_s = extract_film_params(m_shuf, s_ev, oc_ev, device)
            film_records[rname]["gamma"].append(g_r)
            film_records[rname]["beta"].append(b_r)
            film_records[rname]["oc_eof"].append(e_r)
            film_records[rname]["oc_idx"].append(oc_ev)
            film_records[rname]["dates_idx"].append(s_ev_g)
            shuf_records[rname]["gamma"].append(g_s)
            shuf_records[rname]["beta"].append(b_s)
            shuf_records[rname]["oc_eof"].append(e_s)

        for k in sym_keys:
            pz = fold_out[k][:, valid_mask]
            pmm = tf_o.from_sqrt_std(pz, m_ev)
            oof_z[k].append(pz)
            oof_mm[k].append(pmm)

        oof_obs_z.append(pack["y_sqstd"][ev_m])
        oof_obs_mm.append(obs_mm[ev_m][:, valid_mask])
        oof_clim_mm.append(tf_o.clim_mm[m_ev - 1])
        oof_m.append(m_ev)
        oof_y.append(dates[ev_m].year.values)
        oof_ev_idx.append(np.flatnonzero(ev_m))
        print(f"  Fold {fname} done in {time.time() - tf0:.1f}s", flush=True)

    obs_z_c = np.concatenate(oof_obs_z, axis=0)
    obs_mm_c = np.concatenate(oof_obs_mm, axis=0)
    clim_mm_c = np.concatenate(oof_clim_mm, axis=0)
    m_c = np.concatenate(oof_m, axis=0)
    y_c = np.concatenate(oof_y, axis=0)
    wm = np.isin(m_c, [5, 6, 7, 8, 9])
    mse_clim_mm = float(np.mean(np.sum(w[None, :] * (clim_mm_c - obs_mm_c) ** 2, axis=1)))
    mse_clim_z = float(np.mean(np.sum(w[None, :] * (obs_z_c) ** 2, axis=1)))

    # 1. Symmetric Ablation Quantitative Summary
    sym_summary = {}
    acc_series_dict = {}
    print("\n=== SYMMETRIC ABLATION (128m OOS + Warm MJJAS) ===", flush=True)
    for k in sym_keys:
        pz = np.concatenate(oof_z[k], axis=0)
        pmm = np.concatenate(oof_mm[k], axis=0)
        acc_s = weighted_spatial_acc_series(pz, obs_z_c, w)
        acc_series_dict[k] = acc_s
        _, d_tcc, _ = gridwise_tcc(pz, obs_z_c, w)
        rmse_v = float(np.sqrt(np.mean(np.sum(w[None, :] * (pmm - obs_mm_c) ** 2, axis=1))))
        msess_v = float(1.0 - (rmse_v ** 2) / max(mse_clim_mm, 1e-12))
        dmsess_v = float(1.0 - np.mean(np.sum(w[None, :] * (pz - obs_z_c) ** 2, axis=1)) / max(mse_clim_z, 1e-12))
        sym_summary[k] = {
            "dACC_sq_128m": float(np.mean(acc_s)),
            "dACC_sq_MJJAS": float(np.mean(acc_s[wm])),
            "dTCC_sq_128m": float(d_tcc),
            "rmse_mm": rmse_v,
            "msess_mm": msess_v,
            "dMSESS_sq": dmsess_v,
        }
        print(f"  {k:22s} | 128m dACC={sym_summary[k]['dACC_sq_128m']:.4f} | MJJAS={sym_summary[k]['dACC_sq_MJJAS']:.4f} | dTCC={d_tcc:.4f} | RMSE={rmse_v:.2f} | dMSESS={dmsess_v:+.4f}", flush=True)

    # Significance of FiLM_Full vs ShuffledTrain / ShuffledEval / FiLM_ZeroOcean / Concat_Full
    sym_sigs = {}
    for cmp_k in ("NoOcean_Baseline", "Concat_ZeroOcean", "Concat_Full", "FiLM_ZeroOcean", "FiLM_ShuffledTrain", "FiLM_ShuffledEval"):
        sym_sigs[f"FiLM_Full__vs__{cmp_k}_128m"] = paired_significance(acc_series_dict["FiLM_Full"], acc_series_dict[cmp_k], y_c)
        sym_sigs[f"FiLM_Full__vs__{cmp_k}_MJJAS"] = paired_significance(acc_series_dict["FiLM_Full"][wm], acc_series_dict[cmp_k][wm], y_c[wm])

    # Average spatial saliency maps across folds/regimes
    sal_out = {}
    for k, parts in sal_accum.items():
        tot_w = sum(nw for nw, _ in parts)
        sal_out[k] = (sum(nw * mp for nw, mp in parts) / max(tot_w, 1.0)).astype(np.float32)

    # 2. FiLM Parameter PCA, Ocean Correlations & 1000-Trial Permutation Null + Shuffled-Train Control
    # Analyze Warm (AMJJAS) and Cold (ONDJFM) separately!
    rng_null = np.random.default_rng(777)
    # Build deseasonalized ERSST M-2 field (detrended on <=2022) for global SST sensitivity map
    tr_full = np.asarray(dates <= "2022-12-01")
    ersst_m2_anom = deseasonalize_field(ersst_lags[:, 5], months, tr_full, detrend=True, standardize=False)  # (366, 89, 180)
    h500_anom = deseasonalize_field(atm_l1[:, 2], months, tr_full, detrend=False, standardize=True)  # (366, 90, 150)

    interp_stats = {}
    npz_payload = {
        "valid_mask": valid_mask, "china_lats": china_lats, "china_lons": china_lons,
        "ersst_lats": ersst_lats, "ersst_lons": ersst_lons,
        **{f"sal_{k}": v for k, v in sal_out.items()},
    }

    for rname in ("warm", "cold"):
        g_r = np.concatenate(film_records[rname]["gamma"], axis=0)   # (N_r, 32)
        b_r = np.concatenate(film_records[rname]["beta"], axis=0)    # (N_r, 32)
        e_r = np.concatenate(film_records[rname]["oc_eof"], axis=0)  # (N_r, 16)
        oc_r = np.concatenate(film_records[rname]["oc_idx"], axis=0) # (N_r, 10)
        d_idx = np.concatenate(film_records[rname]["dates_idx"], axis=0)

        g_s = np.concatenate(shuf_records[rname]["gamma"], axis=0)
        b_s = np.concatenate(shuf_records[rname]["beta"], axis=0)
        e_s = np.concatenate(shuf_records[rname]["oc_eof"], axis=0)

        # Modulation RMS amplitude (Real vs Shuffled-Train Control!)
        amp_real = {"gamma_rms": float(np.sqrt(np.mean(g_r ** 2))), "beta_rms": float(np.sqrt(np.mean(b_r ** 2))), "oceof_rms": float(np.sqrt(np.mean(e_r ** 2)))}
        amp_shuf = {"gamma_rms": float(np.sqrt(np.mean(g_s ** 2))), "beta_rms": float(np.sqrt(np.mean(b_s ** 2))), "oceof_rms": float(np.sqrt(np.mean(e_s ** 2)))}

        # PCA of gamma and beta
        pca_g = PCA(n_components=2).fit(g_r)
        pg = pca_g.transform(g_r)
        pca_b = PCA(n_components=2).fit(b_r)
        pb = pca_b.transform(b_r)

        # Align PCA sign with ip_grad (idx 0) or nino34 (idx 1)
        if np.corrcoef(pg[:, 0], oc_r[:, 1])[0, 1] < 0:
            pg[:, 0] *= -1
        if np.corrcoef(pb[:, 0], oc_r[:, 1])[0, 1] < 0:
            pb[:, 0] *= -1

        # Channel-wise correlations with 10 Ocean predictors (32 x 10)
        def corr_mat(A, B):
            Ac = A - A.mean(0, keepdims=True)
            Bc = B - B.mean(0, keepdims=True)
            num = Ac.T @ Bc
            den = np.sqrt(np.sum(Ac ** 2, axis=0)[:, None] * np.sum(Bc ** 2, axis=0)[None, :]) + 1e-12
            return num / den

        cg = corr_mat(g_r, oc_r)
        cb = corr_mat(b_r, oc_r)
        cg_mean_abs = np.mean(np.abs(cg), axis=0)
        cb_mean_abs = np.mean(np.abs(cb), axis=0)

        # 1,000-trial permutation null for mean|corr| (shuffling oc_r rows)
        null_g = np.empty((1000, oc_r.shape[1]))
        null_b = np.empty((1000, oc_r.shape[1]))
        for it in range(1000):
            perm_oc = oc_r[rng_null.permutation(len(oc_r))]
            null_g[it] = np.mean(np.abs(corr_mat(g_r, perm_oc)), axis=0)
            null_b[it] = np.mean(np.abs(corr_mat(b_r, perm_oc)), axis=0)

        # Global SST correlation map with FiLM PC1 (real vs shuffled-train PC1)
        sst_sub = ersst_m2_anom[d_idx]  # (N_r, 89, 180)
        h5_sub = h500_anom[d_idx]       # (N_r, 90, 150)

        def spatial_corr(field_3d, vec_1d):
            if np.std(vec_1d) < 1e-10:
                return np.zeros(field_3d.shape[1:], dtype=np.float32)
            va = vec_1d - np.mean(vec_1d)
            fa = field_3d - np.mean(field_3d, axis=0, keepdims=True)
            num = np.sum(fa * va[:, None, None], axis=0)
            den = np.sqrt(np.sum(fa ** 2, axis=0) * np.sum(va ** 2)) + 1e-12
            return np.where(np.isfinite(num / den), num / den, np.nan).astype(np.float32)

        sst_map_g1 = spatial_corr(sst_sub, pg[:, 0])
        sst_map_b1 = spatial_corr(sst_sub, pb[:, 0])
        h5_map_g1 = spatial_corr(h5_sub, pg[:, 0])

        # Shuffled-train control PC1 SST map
        pg_shuf = PCA(n_components=2).fit_transform(g_s) if np.std(g_s) > 1e-8 else np.zeros((len(g_s), 2))
        sst_map_shuf = spatial_corr(sst_sub, pg_shuf[:, 0])

        interp_stats[rname] = {
            "n_months": int(len(d_idx)),
            "amp_real": amp_real,
            "amp_shuffled_train": amp_shuf,
            "amp_ratio_real_over_shuf": {k: float(amp_real[k] / max(amp_shuf[k], 1e-8)) for k in amp_real},
            "pca_gamma_var_ratio": [float(v) for v in pca_g.explained_variance_ratio_],
            "pca_beta_var_ratio": [float(v) for v in pca_b.explained_variance_ratio_],
            "pc1_corr_nino34": {"gamma": float(np.corrcoef(pg[:, 0], oc_r[:, 1])[0, 1]), "beta": float(np.corrcoef(pb[:, 0], oc_r[:, 1])[0, 1])},
            "pc1_corr_ip_grad": {"gamma": float(np.corrcoef(pg[:, 0], oc_r[:, 0])[0, 1]), "beta": float(np.corrcoef(pb[:, 0], oc_r[:, 0])[0, 1])},
            "ocean_names": CANONICAL_OCEAN_10,
            "gamma_mean_abs_corr": [float(v) for v in cg_mean_abs],
            "beta_mean_abs_corr": [float(v) for v in cb_mean_abs],
            "null95_gamma_mean_abs_corr": [float(v) for v in np.percentile(null_g, 95, axis=0)],
            "null99_gamma_mean_abs_corr": [float(v) for v in np.percentile(null_g, 99, axis=0)],
            "null95_beta_mean_abs_corr": [float(v) for v in np.percentile(null_b, 95, axis=0)],
        }
        npz_payload[f"{rname}_pg"] = pg.astype(np.float32)
        npz_payload[f"{rname}_pb"] = pb.astype(np.float32)
        npz_payload[f"{rname}_oc"] = oc_r.astype(np.float32)
        npz_payload[f"{rname}_cg"] = cg.astype(np.float32)
        npz_payload[f"{rname}_cb"] = cb.astype(np.float32)
        npz_payload[f"{rname}_sst_map_g1"] = sst_map_g1
        npz_payload[f"{rname}_sst_map_b1"] = sst_map_b1
        npz_payload[f"{rname}_h5_map_g1"] = h5_map_g1
        npz_payload[f"{rname}_sst_map_shuf"] = sst_map_shuf

        print(
            f"\n  [{rname.upper()}] Amp Real/Shuf: gamma={amp_real['gamma_rms']:.4f}/{amp_shuf['gamma_rms']:.4f} ({interp_stats[rname]['amp_ratio_real_over_shuf']['gamma_rms']:.1f}x) | "
            f"PC1 corr(Niño3.4)={interp_stats[rname]['pc1_corr_nino34']['gamma']:+.3f}, corr(ip_grad)={interp_stats[rname]['pc1_corr_ip_grad']['gamma']:+.3f}",
            flush=True,
        )

    out_json = {"symmetric_ablation": sym_summary, "symmetric_sigs": sym_sigs, "interpretability": interp_stats}
    (exp_dir / "exp12_interpretability.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    np.savez_compressed(exp_dir / "exp12_interpretability_arrays.npz", **npz_payload)
    print(f"\nEXP12 COMPLETE in {time.time() - t0:.1f}s. Saved to {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
