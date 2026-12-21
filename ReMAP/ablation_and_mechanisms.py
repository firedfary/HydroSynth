"""Real ablation, hyperparameter sweep, multi-seed reproducibility, LOVO, and FiLM mechanism diagnostics.

Supports parallel execution across multiple CPU processes/threads and shared CUDA GPU.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ReMAP.features_multilead import CANONICAL_OCEAN_10, build_fold_tensors, load_lead_aligned_raw
from ReMAP.models import (
    LeakFreeRecencyTransferEngine,
    ReMAPPhysFiLMNet,
    build_eof_grid,
    train_phys_gpu,
)
from ReMAP.paths_config import RAW_CACHE_DIR, paths
from ReMAP.targets_and_metrics import (
    PrecipitationTransforms,
    compute_area_weights,
    gridwise_tcc,
    paired_significance,
    weighted_spatial_acc_series,
)
from ReMAP.train_and_eval import COLD_LOC_IDS, FOLDS, WARM_LOC_IDS, _calibrate_pattern_to_z

REGIMES = [
    ("Warm", [4, 5, 6, 7, 8, 9], WARM_LOC_IDS, 0.8, 1.5, 2.0, 1.2),
    ("Cold", [10, 11, 12, 1, 2, 3], COLD_LOC_IDS, 1.5, 4.5, 5.0, 2.0),
]


def _prepare_lead1_folds(raw: dict) -> Tuple[List[dict], np.ndarray, np.ndarray]:
    dates = raw["dates"]
    months = raw["months"]
    valid_mask = raw["valid_mask"]
    w = compute_area_weights(raw["china_lats"], valid_mask)
    fold_packs = []
    for fname, tr_end, ev_start, ev_end in FOLDS:
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        pack = build_fold_tensors(raw, tr_m)
        sqanom_scale = float(np.std(pack["y_sqanom"][tr_m])) + 1e-6
        y_sqanom_g = np.zeros_like(pack["y_sqstd_grid"])
        y_sqanom_g[:, 0, valid_mask] = pack["y_sqanom"] / sqanom_scale
        pack["sqanom_scale"] = sqanom_scale
        pack["y_sqanom_grid"] = y_sqanom_g
        fold_packs.append({
            "name": fname,
            "tr_m": tr_m,
            "ev_m": ev_m,
            "tr_idx": np.flatnonzero(tr_m),
            "ev_idx": np.flatnonzero(ev_m),
            "m_ev": months[ev_m],
            "y_ev": dates[ev_m].year.values,
            "obs_mm_ev": raw["obs_mm"][ev_m][:, valid_mask],
            "pack": pack,
        })
    return fold_packs, w, valid_mask


def _train_wc_fold(
    fp: dict,
    months: np.ndarray,
    valid_mask: np.ndarray,
    w_flat_t: torch.Tensor,
    valid_flat_t: torch.Tensor,
    device: torch.device,
    seeds: Tuple[int, ...],
    is_sqanom: bool = False,
    shuffle_ocean_train: bool = False,
    return_models: bool = False,
):
    tr_m, ev_m, m_ev, pack = fp["tr_m"], fp["ev_m"], fp["m_ev"], fp["pack"]
    xw_4deg, xe_wide, xl_full = pack["xw_4deg"], pack["X_wide_lp"], pack["x_local_120"]
    oc_feat, seas = pack["ocean_idx"], pack["season"]
    target_g = pack["y_sqanom_grid"] if is_sqanom else pack["y_sqstd_grid"]
    target_raw = (pack["y_sqanom"] / pack["sqanom_scale"]) if is_sqanom else pack["y_sqstd"]

    out = np.zeros((int(ev_m.sum()), 120, 140), dtype=np.float32)
    regime_artifacts = {}
    for rname, s_months, l_ids, wd_b, wd_w, wd_o, reg_w in REGIMES:
        s_tr = np.flatnonzero(tr_m & np.isin(months, s_months))
        s_ev_g = np.flatnonzero(ev_m & np.isin(months, s_months))
        s_ev_l = np.isin(m_ev, s_months)
        if len(s_ev_g) == 0:
            continue
        eof_s = build_eof_grid(target_raw[s_tr], valid_mask, k=16)
        xl_sub = xl_full[:, l_ids]

        def make_model():
            return ReMAPPhysFiLMNet(
                xw_4deg.shape[1], xe_wide.shape[1], len(l_ids),
                eof_s, ocean_dim=oc_feat.shape[1], use_ocean_film=True,
                dropout=0.45, cond_drop=0.25,
            )

        res = train_phys_gpu(
            make_model,
            xw_4deg[s_tr], xe_wide[s_tr], xl_sub[s_tr], seas[s_tr], oc_feat[s_tr], target_g[s_tr],
            xw_4deg[s_ev_g], xe_wide[s_ev_g], xl_sub[s_ev_g], seas[s_ev_g], oc_feat[s_ev_g],
            w_flat_t, valid_flat_t, device,
            seeds=seeds, epochs=40, batch_size=24, lr=1.0e-3,
            wd_base=wd_b, wd_wide=wd_w, wd_ocean=wd_o, noise_std=0.22, mixup_prob=0.35, reg_weight=reg_w,
            shuffle_ocean_train=shuffle_ocean_train, return_models=return_models,
        )
        out[s_ev_l] = res[0]
        if return_models:
            regime_artifacts[rname] = {
                "models_cpu": res[2],
                "s_ev_g": s_ev_g,
                "s_ev_l": s_ev_l,
                "l_ids": l_ids,
                "xw_ev": xw_4deg[s_ev_g],
                "xe_ev": xe_wide[s_ev_g],
                "xl_ev": xl_sub[s_ev_g],
                "se_ev": seas[s_ev_g],
                "oc_ev": oc_feat[s_ev_g],
            }

    v = out[:, valid_mask]
    if is_sqanom:
        v = (v * pack["sqanom_scale"]) / pack["tf_o"].std_sqrt[m_ev - 1]
    return (v, regime_artifacts) if return_models else v


def _replicate_worker(args: Tuple[int, Tuple[int, ...]]) -> dict:
    """Spawned worker for one disjoint-seed 5-seed replicate on Lead 1."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ri, sg = args
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_lead_aligned_raw(RAW_CACHE_DIR, lead=1)
    fold_packs, w, valid_mask = _prepare_lead1_folds(raw)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    months = raw["months"]

    obs_z = np.concatenate([fp["pack"]["y_sqstd"][fp["ev_m"]] for fp in fold_packs], axis=0)
    obs_mm = np.concatenate([fp["obs_mm_ev"] for fp in fold_packs], axis=0)
    seas5_z = np.concatenate([fp["pack"]["s_sqstd"][fp["ev_m"]] for fp in fold_packs], axis=0)
    y_all = np.concatenate([fp["y_ev"] for fp in fold_packs], axis=0)
    folds_all = np.concatenate([np.full(int(fp["ev_m"].sum()), i) for i, fp in enumerate(fold_packs)], axis=0)
    ref_acc = weighted_spatial_acc_series(seas5_z, obs_z, w)

    pz_list, pmm_list = [], []
    for fp in fold_packs:
        z_std = _train_wc_fold(fp, months, valid_mask, w_flat_t, valid_flat_t, device, sg, is_sqanom=False)
        z_sa = _train_wc_fold(fp, months, valid_mask, w_flat_t, valid_flat_t, device, sg, is_sqanom=True)
        pz = 0.50 * z_std + 0.50 * z_sa
        pz_list.append(pz)
        pmm_list.append(fp["pack"]["tf_o"].from_sqrt_std(pz, fp["m_ev"]))
    pz_cat = np.concatenate(pz_list, axis=0)
    pmm_cat = np.concatenate(pmm_list, axis=0)
    acc_s = weighted_spatial_acc_series(pz_cat, obs_z, w)
    sig = paired_significance(acc_s, ref_acc, y_all)
    blind = folds_all == 3
    row = {
        "replicate": ri,
        "seeds": list(sg),
        "dACC_128m": float(np.mean(acc_s)),
        "dTCC_128m": float(gridwise_tcc(pz_cat, obs_z, w)[1]),
        "RMSE_128m": float(np.sqrt(np.mean(np.sum(w[None, :] * (pmm_cat - obs_mm) ** 2, axis=1)))),
        "wilcoxon_p_vs_seas5": sig["wilcoxon_p"],
        "dACC_21m_blind": float(np.mean(acc_s[blind])),
    }
    print(f"  [Rep {ri}] seeds={list(sg)} -> 128m dACC={row['dACC_128m']:+.4f} (p={sig['wilcoxon_p']:.4f}) 21m={row['dACC_21m_blind']:+.4f}", flush=True)
    return row


def run_reproducibility_replicates(max_workers: int = 5) -> dict:
    """5 disjoint 5-seed replicates of Lead-1 PhysFiLM_DualTarget run concurrently across processes."""
    seed_groups = [
        (42, 43, 44, 45, 46),
        (101, 102, 103, 104, 105),
        (201, 202, 203, 204, 205),
        (301, 302, 303, 304, 305),
        (401, 402, 403, 404, 405),
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, len(seed_groups)), mp_context=ctx) as ex:
        rep_rows = list(ex.map(_replicate_worker, list(enumerate(seed_groups, start=1))))
    rep_rows.sort(key=lambda x: x["replicate"])
    daccs = [r["dACC_128m"] for r in rep_rows]
    blind_daccs = [r["dACC_21m_blind"] for r in rep_rows]
    return {
        "replicates": rep_rows,
        "summary": {
            "dACC_128m_mean": float(np.mean(daccs)),
            "dACC_128m_std": float(np.std(daccs)),
            "dACC_21m_mean": float(np.mean(blind_daccs)),
            "dACC_21m_std": float(np.std(blind_daccs)),
        },
    }


def _mas_spec_worker(spec_item: Tuple[str, float | int, tuple]) -> Tuple[str, float | int, dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    kind, val, spec = spec_item
    raw = load_lead_aligned_raw(RAW_CACHE_DIR, lead=1)
    dates, months, valid_mask = raw["dates"], raw["months"], raw["valid_mask"]
    w = compute_area_weights(raw["china_lats"], valid_mask)
    obs_v = raw["obs_mm"][:, valid_mask]
    ec_v = raw["ec_tp_china"][:, valid_mask]
    nv, jv = raw["ncep_valid"], raw["jma_valid"]
    eng = LeakFreeRecencyTransferEngine(w, n_inner_splits=4, inner_test_size=21)

    preds, obs_zs, folds_all_l = [], [], []
    for fi, (_, tr_end, ev_start, ev_end) in enumerate(FOLDS):
        tr_m = np.asarray(dates <= tr_end)
        ev_m = np.asarray((dates >= ev_start) & (dates <= ev_end))
        tf_o = PrecipitationTransforms(raw["obs_mm"], months, valid_mask, tr_m)
        tf_s = PrecipitationTransforms(raw["ec_tp_china"], months, valid_mask, tr_m)
        y_sq = tf_o.to_sqrt_std(obs_v, months).astype(np.float32)
        s_sq = tf_s.to_sqrt_std(ec_v, months).astype(np.float32)
        n_sq = np.full_like(s_sq, np.nan)
        if (tr_m & nv).sum() >= 36:
            tf_n = PrecipitationTransforms(np.nan_to_num(raw["ncep_tp_china"], nan=0.0), months, valid_mask, tr_m & nv)
            n_sq[nv] = tf_n.to_sqrt_std(raw["ncep_tp_china"][nv][:, valid_mask], months[nv]).astype(np.float32)
        j_sq = np.full_like(s_sq, np.nan)
        if (tr_m & jv).sum() >= 36:
            tf_j = PrecipitationTransforms(np.nan_to_num(raw["jma_tp_china"], nan=0.0), months, valid_mask, tr_m & jv)
            j_sq[jv] = tf_j.to_sqrt_std(raw["jma_tp_china"][jv][:, valid_mask], months[jv]).astype(np.float32)

        res = eng.fit_predict(np.flatnonzero(tr_m), np.flatnonzero(ev_m), s_sq, n_sq, j_sq, y_sq, dates, fixed_spec=spec)
        preds.append(_calibrate_pattern_to_z(res["oof_preds"], res["oof_tgts"], res["test_pred"], w))
        obs_zs.append(y_sq[ev_m])
        folds_all_l.append(np.full(int(ev_m.sum()), fi))

    p_cat = np.concatenate(preds, axis=0)
    obs_z = np.concatenate(obs_zs, axis=0)
    folds_all = np.concatenate(folds_all_l, axis=0)
    acc = weighted_spatial_acc_series(p_cat, obs_z, w)
    out = {
        "dACC_128m": float(np.mean(acc)),
        "dTCC_128m": float(gridwise_tcc(p_cat, obs_z, w)[1]),
        "dACC_21m_blind": float(np.mean(acc[folds_all == 3])),
    }
    return kind, val, out


def run_mas_hyperparam_sweeps_parallel(max_workers: int = 8) -> dict:
    """Real 4-fold hyperparameter sweeps on Lead-1 MAS Transfer across multi-core processes."""
    tasks = [
        ("hl", hl, (20, 1000.0, 0.5, 0.5, hl))
        for hl in (0, 24, 48, 60, 96, 120, 180)
    ] + [
        ("aux", aw, (20, 1000.0, aw, 0.5, 120))
        for aw in (0.0, 0.15, 0.25, 0.50, 0.75, 1.0)
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks)), mp_context=ctx) as ex:
        results = list(ex.map(_mas_spec_worker, tasks))

    hl_sweep = [{"recency_halflife": v, **res} for k, v, res in results if k == "hl"]
    aux_sweep = [{"aux_weight": v, **res} for k, v, res in results if k == "aux"]
    return {"recency_halflife_sweep": hl_sweep, "aux_weight_sweep": aux_sweep}


def run_hybrid_blend_sweep(exp_dir: Path) -> dict:
    """Real hybrid blend sensitivity sweep across Lead 0-5 from saved NPZ predictions."""
    out = {}
    for lead in range(6):
        npz_path = exp_dir / f"lead{lead}_predictions.npz"
        if not npz_path.exists():
            continue
        npz = np.load(npz_path)
        obs_z = npz["obs_z"]
        folds = npz["folds"]
        valid_mask = npz["valid_mask"]
        china_lats = npz["china_lats"]
        w = compute_area_weights(china_lats, valid_mask)
        z_dl = npz["z_PhysFiLM_DualTarget"].astype(np.float64)
        z_an = npz["z_Analytical_PhysMOS"].astype(np.float64)
        z_ms = npz["z_ReMAP_MAS_Transfer"].astype(np.float64)
        sd_dl = float(np.std(z_dl)) + 1e-6
        z_an_s = z_an * (sd_dl / (float(np.std(z_an)) + 1e-6))
        z_ms_s = z_ms * (sd_dl / (float(np.std(z_ms)) + 1e-6))
        z_stat = 0.70 * z_an_s + 0.30 * z_ms_s

        rows = []
        for alpha in np.round(np.linspace(0.0, 1.0, 11), 2):
            zp = float(alpha) * z_dl + (1.0 - float(alpha)) * z_stat
            acc = weighted_spatial_acc_series(zp, obs_z, w)
            rows.append({
                "dl_weight": float(alpha),
                "dACC_128m": float(np.mean(acc)),
                "dTCC_128m": float(gridwise_tcc(zp, obs_z, w)[1]),
                "dACC_21m_blind": float(np.mean(acc[folds == 3])),
            })
        out[f"lead_{lead}"] = rows
    return out


def _eval_with_zero_mode(fold_artifacts: List[dict], fold_packs: List[dict], valid_mask: np.ndarray, w: np.ndarray, mode: str,
                         zero_slice: dict | None = None) -> dict:
    preds_z, preds_mm = [], []
    obs_z = np.concatenate([fp["pack"]["y_sqstd"][fp["ev_m"]] for fp in fold_packs], axis=0)
    obs_mm = np.concatenate([fp["obs_mm_ev"] for fp in fold_packs], axis=0)
    for fa, fp in zip(fold_artifacts, fold_packs):
        out_g = np.zeros((int(fp["ev_m"].sum()), 120, 140), dtype=np.float32)
        for _, art in fa.items():
            xw = art["xw_ev"].copy()
            xe = art["xe_ev"].copy()
            xl = art["xl_ev"].copy()
            se = art["se_ev"].copy()
            oc = art["oc_ev"].copy()

            if mode == "ZeroOcean":
                oc[:] = 0.0
            elif mode == "ZeroAtm":
                xw[:], xe[:], xl[:] = 0.0, 0.0, 0.0
            elif mode == "ZeroWide":
                xw[:], xe[:] = 0.0, 0.0
            elif mode == "ZeroLocal":
                xl[:] = 0.0
            elif mode == "CustomSlice" and zero_slice is not None:
                if "xw_idx" in zero_slice:
                    xw[:, zero_slice["xw_idx"]] = 0.0
                if "xe_idx" in zero_slice:
                    xe[:, zero_slice["xe_idx"]] = 0.0
                if "xl_raw_ids" in zero_slice:
                    l_map = {rid: li for li, rid in enumerate(art["l_ids"])}
                    for rid in zero_slice["xl_raw_ids"]:
                        if rid in l_map:
                            xl[:, l_map[rid]] = 0.0
                if "oc_idx" in zero_slice:
                    oc[:, zero_slice["oc_idx"]] = 0.0

            tens = tuple(torch.from_numpy(a) for a in (xw, xe, xl, se, oc))
            r_preds = []
            for m in art["models_cpu"]:
                m.eval()
                with torch.no_grad():
                    r_preds.append(m(*tens)[:, 0].numpy())
            out_g[art["s_ev_l"]] = np.mean(r_preds, axis=0)
        vz = out_g[:, valid_mask]
        preds_z.append(vz)
        preds_mm.append(fp["pack"]["tf_o"].from_sqrt_std(vz, fp["m_ev"]))
    pz_cat = np.concatenate(preds_z, axis=0)
    pmm_cat = np.concatenate(preds_mm, axis=0)
    acc_s = weighted_spatial_acc_series(pz_cat, obs_z, w)
    folds_all = np.concatenate([np.full(int(fp["ev_m"].sum()), i) for i, fp in enumerate(fold_packs)], axis=0)
    return {
        "dACC_128m": float(np.mean(acc_s)),
        "dTCC_128m": float(gridwise_tcc(pz_cat, obs_z, w)[1]),
        "RMSE_128m": float(np.sqrt(np.mean(np.sum(w[None, :] * (pmm_cat - obs_mm) ** 2, axis=1)))),
        "dACC_21m_blind": float(np.mean(acc_s[folds_all == 3])),
        "acc_series": acc_s,
    }


def _shuffled_ocean_worker(_: int) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_lead_aligned_raw(RAW_CACHE_DIR, lead=1)
    fold_packs, w, valid_mask = _prepare_lead1_folds(raw)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    shuf_preds = [
        _train_wc_fold(
            fp, raw["months"], valid_mask, w_flat_t, valid_flat_t, device,
            seeds=(42, 43, 44, 45, 46), is_sqanom=False, shuffle_ocean_train=True, return_models=False,
        )
        for fp in fold_packs
    ]
    return np.concatenate(shuf_preds, axis=0)


def run_causal_controls_and_film_audit() -> dict:
    """Symmetric zero-condition, ShuffledOceanTrain control, vectorized 1000-trial FiLM audit, and parallel LOVO."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_lead_aligned_raw(RAW_CACHE_DIR, lead=1)
    fold_packs, w, valid_mask = _prepare_lead1_folds(raw)
    w_flat_t = torch.from_numpy(w.astype(np.float32)).to(device)
    valid_flat_t = torch.from_numpy(valid_mask.reshape(-1)).to(device)
    months = raw["months"]

    obs_z = np.concatenate([fp["pack"]["y_sqstd"][fp["ev_m"]] for fp in fold_packs], axis=0)
    y_all = np.concatenate([fp["y_ev"] for fp in fold_packs], axis=0)
    seas5_z = np.concatenate([fp["pack"]["s_sqstd"][fp["ev_m"]] for fp in fold_packs], axis=0)
    folds_all = np.concatenate([np.full(int(fp["ev_m"].sum()), i) for i, fp in enumerate(fold_packs)], axis=0)
    ref_acc = weighted_spatial_acc_series(seas5_z, obs_z, w)

    # Launch ShuffledOceanTrain concurrently in background process while training Normal baseline here!
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        shuf_future = ex.submit(_shuffled_ocean_worker, 0)

        fold_arts = []
        for fp in fold_packs:
            _, arts = _train_wc_fold(
                fp, months, valid_mask, w_flat_t, valid_flat_t, device,
                seeds=(42, 43, 44, 45, 46), is_sqanom=False, shuffle_ocean_train=False, return_models=True,
            )
            fold_arts.append(arts)
        shuf_cat = shuf_future.result()

    # 2. Symmetric inference ablations in parallel threads
    mode_names = ("Normal", "ZeroOcean", "ZeroAtm", "ZeroWide", "ZeroLocal")
    with ThreadPoolExecutor(max_workers=5) as tex:
        mode_results = dict(zip(
            mode_names,
            tex.map(lambda md: _eval_with_zero_mode(fold_arts, fold_packs, valid_mask, w, md), mode_names),
        ))

    modes = {}
    for md, res in mode_results.items():
        sig_s5 = paired_significance(res["acc_series"], ref_acc, y_all)
        modes[md] = {k: v for k, v in res.items() if k != "acc_series"}
        modes[md]["sig_vs_seas5"] = sig_s5

    norm_acc = mode_results["Normal"]["acc_series"]
    shuf_acc = weighted_spatial_acc_series(shuf_cat, obs_z, w)
    modes["ShuffledOceanTrain"] = {
        "dACC_128m": float(np.mean(shuf_acc)),
        "dTCC_128m": float(gridwise_tcc(shuf_cat, obs_z, w)[1]),
        "dACC_21m_blind": float(np.mean(shuf_acc[folds_all == 3])),
        "sig_Normal_minus_Shuffled": paired_significance(norm_acc, shuf_acc, y_all),
    }
    modes["Normal"]["sig_vs_ZeroOcean"] = paired_significance(norm_acc, mode_results["ZeroOcean"]["acc_series"], y_all)

    # 4. FiLM gamma/beta mechanism correlation & vectorized 1,000-trial permutation test
    film_audit = {}
    rng = np.random.default_rng(42)
    key_ocean = {
        "ip_grad_fcstL": CANONICAL_OCEAN_10.index("ip_grad_fcstL"),
        "nino34_fcstL": CANONICAL_OCEAN_10.index("nino34_fcstL"),
        "nino34_d5m": CANONICAL_OCEAN_10.index("nino34_d5m"),
        "iobw_fcstL": CANONICAL_OCEAN_10.index("iobw_fcstL"),
        "dmi_d5m": CANONICAL_OCEAN_10.index("dmi_d5m"),
        "pdo_proxy_obs": CANONICAL_OCEAN_10.index("pdo_proxy_obs"),
        "kuroshio_obs": CANONICAL_OCEAN_10.index("kuroshio_obs"),
    }
    for rname in ("Warm", "Cold"):
        g_norms, b_norms, oc_list = [], [], []
        for fa in fold_arts:
            art = fa[rname]
            inp = torch.cat([torch.from_numpy(art["oc_ev"]), torch.from_numpy(art["se_ev"])], dim=1)
            gs, bs = [], []
            for m in art["models_cpu"]:
                m.eval()
                with torch.no_grad():
                    oh = m.oc_enc(inp)
                    g, b = m.oc_film(oh).chunk(2, dim=1)
                    gs.append((1.0 + 0.4 * torch.tanh(g)).numpy())
                    bs.append((0.4 * torch.tanh(b)).numpy())
            g_norms.append(np.linalg.norm(np.mean(gs, axis=0) - 1.0, axis=1))
            b_norms.append(np.linalg.norm(np.mean(bs, axis=0), axis=1))
            oc_list.append(art["oc_ev"])
        g_vec = np.concatenate(g_norms)
        b_vec = np.concatenate(b_norms)
        oc_mat = np.concatenate(oc_list, axis=0)
        gv = (g_vec - g_vec.mean()) / (np.linalg.norm(g_vec - g_vec.mean()) + 1e-12)
        bv = (b_vec - b_vec.mean()) / (np.linalg.norm(b_vec - b_vec.mean()) + 1e-12)
        perm_idx = np.argsort(rng.random((1000, len(gv))), axis=1)

        reg_corrs = {}
        for oname, oidx in key_ocean.items():
            ov = oc_mat[:, oidx]
            ov_c = (ov - ov.mean()) / (np.linalg.norm(ov - ov.mean()) + 1e-12)
            r_g = float(ov_c @ gv)
            r_b = float(ov_c @ bv)
            ov_perm = ov_c[perm_idx]
            null_g = np.abs(ov_perm @ gv)
            null_b = np.abs(ov_perm @ bv)
            reg_corrs[oname] = {
                "r_gamma_norm": r_g,
                "perm_p_gamma": float((np.sum(null_g >= abs(r_g)) + 1) / 1001.0),
                "r_beta_norm": r_b,
                "perm_p_beta": float((np.sum(null_b >= abs(r_b)) + 1) / 1001.0),
            }
        film_audit[rname] = {"n_months": int(len(g_vec)), "correlations": reg_corrs}

    # 5. Parallel LOVO predictor importance across wide, local, and ocean groups
    base_dacc = modes["Normal"]["dACC_128m"]
    base_rmse = modes["Normal"]["RMSE_128m"]
    lovo_groups = [
        ("Wide_tp", {"xw_idx": [0, 8], "xe_idx": list(range(0, 6))}),
        ("Wide_h200", {"xw_idx": [1, 9]}),
        ("Wide_h500", {"xw_idx": [2, 10], "xe_idx": list(range(6, 12))}),
        ("Wide_slp", {"xw_idx": [3, 11], "xe_idx": list(range(12, 18))}),
        ("Wide_t850", {"xw_idx": [4, 12]}),
        ("Wide_u200", {"xw_idx": [5, 13]}),
        ("Wide_uv850", {"xw_idx": [6, 7, 14, 15], "xe_idx": list(range(18, 30))}),
        ("Local_tp_multiscale", {"xl_raw_ids": [0, 1, 2, 3, 4, 5, 6]}),
        ("Local_circ_lp", {"xl_raw_ids": [12, 13, 14, 15, 16]}),
        ("Ocean_ENSO_group", {"oc_idx": [0, 1, 2, 3, 9]}),
        ("Ocean_Indian_group", {"oc_idx": [4, 6]}),
        ("Ocean_WNP_PDO_Kuroshio", {"oc_idx": [5, 7, 8]}),
    ]
    with ThreadPoolExecutor(max_workers=min(8, len(lovo_groups))) as tex:
        lovo_res = list(tex.map(lambda item: _eval_with_zero_mode(fold_arts, fold_packs, valid_mask, w, "CustomSlice", item[1]), lovo_groups))
    lovo_rows = [
        {
            "predictor_group": gname,
            "dACC_128m": r["dACC_128m"],
            "delta_dACC": float(r["dACC_128m"] - base_dacc),
            "RMSE_128m": r["RMSE_128m"],
            "delta_RMSE": float(r["RMSE_128m"] - base_rmse),
        }
        for (gname, _), r in zip(lovo_groups, lovo_res)
    ]
    lovo_rows.sort(key=lambda x: x["delta_dACC"])

    return {"symmetric_and_causal_controls": modes, "film_mechanism_audit": film_audit, "lovo_importance": lovo_rows}


def main():
    t0 = time.time()
    exp_dir = paths.get_exp_dir("remap_v2_multilead_4fold")
    n_cpu = os.cpu_count() or 8
    print(f"[ablation_and_mechanisms] CPU cores={n_cpu}, CUDA={torch.cuda.is_available()}, exp_dir={exp_dir}", flush=True)

    report = {"lead_focus": 1}

    print("[1/4] Running 5 disjoint-seed replicates concurrently (5 processes) + MAS sweeps (8 processes)...", flush=True)
    with ThreadPoolExecutor(max_workers=2) as suite_ex:
        fut_rep = suite_ex.submit(run_reproducibility_replicates, 5)
        fut_mas = suite_ex.submit(run_mas_hyperparam_sweeps_parallel, min(10, max(4, n_cpu // 2)))
        report["reproducibility_5rep"] = fut_rep.result()
        report["mas_sweeps"] = fut_mas.result()

    print(f"  -> Mean 128m dACC = {report['reproducibility_5rep']['summary']['dACC_128m_mean']:+.4f} "
          f"+/- {report['reproducibility_5rep']['summary']['dACC_128m_std']:.4f}", flush=True)

    print("[2/4] Running causal controls, FiLM permutation audit, and parallel LOVO on Lead 1...", flush=True)
    report.update(run_causal_controls_and_film_audit())

    if (exp_dir / "lead0_predictions.npz").exists():
        print("[3/4] Computing real hybrid blend sweeps across Lead 0-5 from saved NPZs...", flush=True)
        report["hybrid_blend_sweep_lead0_5"] = run_hybrid_blend_sweep(exp_dir)
    else:
        print("[3/4] Skipping hybrid blend sweep (missing Lead 0-5 NPZs).", flush=True)

    out_path = exp_dir / "remap_v2_ablations.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ablation_and_mechanisms] Completed in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
