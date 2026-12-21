"""Unit tests for the refactored ReMAP subproject."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ReMAP.models import (
    LeakFreeSeasonalStackingEngine,
    ReMAPConcatNet,
    ReMAPPhysFiLMNet,
)
from ReMAP.targets_and_metrics import (
    PrecipitationTransforms,
    compute_area_weights,
    weighted_spatial_acc_series,
)


class TestReMAPRefactored(unittest.TestCase):
    def test_jensen_correction_unbiased_mean(self):
        """Zero anomaly in sqrt_std/sqrt_anom must invert cleanly to training climatology mm."""
        rng = np.random.default_rng(42)
        T, H, W = 120, 4, 4
        mask = np.ones((H, W), dtype=bool)
        dates = pd.date_range("2000-01-01", periods=T, freq="MS")
        months = np.asarray(dates.month)
        obs_mm = rng.gamma(shape=1.5, scale=40.0, size=(T, H, W)).astype(np.float32)
        tr_m = np.ones(T, dtype=bool)

        tf = PrecipitationTransforms(obs_mm, months, mask, tr_m)
        zero_anom = np.zeros((12, int(mask.sum())), dtype=np.float64)
        inv_std = tf.from_sqrt_std(zero_anom, np.arange(1, 13))
        inv_anom = tf.from_sqrt_anom(zero_anom, np.arange(1, 13))
        np.testing.assert_allclose(inv_std, tf.clim_mm, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(inv_anom, tf.clim_mm, rtol=1e-6, atol=1e-6)

    def test_leakfree_stacking_no_eval_leakage(self):
        """Mutating eval target values must not alter Stacking predictions on eval dates."""
        rng = np.random.default_rng(7)
        T, N = 140, 30
        dates = pd.date_range("2005-01-01", periods=T, freq="MS")
        w = np.full(N, 1.0 / N)
        ec_v = rng.normal(size=(T, N)).astype(np.float32)
        nc_v = rng.normal(size=(T, N)).astype(np.float32)
        y_v = rng.normal(size=(T, N)).astype(np.float32)

        tr_idx = np.arange(0, 120)
        ev_idx = np.arange(120, 140)
        eng = LeakFreeSeasonalStackingEngine(w, n_inner_splits=3, inner_test_size=15)
        r1 = eng.fit_predict(tr_idx, ev_idx, lead=1, ec_v=ec_v, ncep_v=nc_v, y_v=y_v, dates=dates)

        y_v_mut = y_v.copy()
        y_v_mut[ev_idx] += 100.0
        r2 = eng.fit_predict(tr_idx, ev_idx, lead=1, ec_v=ec_v, ncep_v=nc_v, y_v=y_v_mut, dates=dates)
        np.testing.assert_allclose(r1["test_pred"], r2["test_pred"], atol=1e-5)
        np.testing.assert_allclose(r1["oof_preds"], r2["oof_preds"], atol=1e-6)

        # Arbitrary corruption of eval targets from step k onward must not affect test_pred[:k+2] at lead=1
        y_v_corrupt = y_v.copy()
        y_v_corrupt[ev_idx[10:]] = rng.normal(scale=50.0, size=(len(ev_idx) - 10, N)).astype(np.float32)
        r3 = eng.fit_predict(tr_idx, ev_idx, lead=1, ec_v=ec_v, ncep_v=nc_v, y_v=y_v_corrupt, dates=dates)
        np.testing.assert_allclose(r1["test_pred"][:12], r3["test_pred"][:12], atol=1e-6)
        np.testing.assert_allclose(r1["oof_preds"], r3["oof_preds"], atol=1e-6)

    def test_film_and_concat_shapes_and_zero_init(self):
        """Verify parameter budget (~6k-7k) and zero-init residual behavior."""
        eof = torch.randn(16, 120, 140)
        m_film = ReMAPPhysFiLMNet(wide_ch=16, wide_eof_dim=30, local_ch=10, eof_basis_grid=eof)
        m_cat = ReMAPConcatNet(wide_ch=16, wide_eof_dim=30, local_ch=10, eof_basis_grid=eof)
        n_film = sum(p.numel() for p in m_film.parameters())
        n_cat = sum(p.numel() for p in m_cat.parameters())
        self.assertLess(n_film, 8000)
        self.assertLess(n_cat, 8000)

        B = 4
        xw = torch.randn(B, 16, 22, 37)
        xe = torch.randn(B, 30)
        xl = torch.randn(B, 10, 120, 140)
        se = torch.randn(B, 4)
        oc = torch.randn(B, 10)
        m_film.eval()
        m_cat.eval()
        out_f = m_film(xw, xe, xl, se, oc)
        out_c = m_cat(xw, xe, xl, se, oc)
        self.assertEqual(out_f.shape, (B, 1, 120, 140))
        self.assertEqual(out_c.shape, (B, 1, 120, 140))
        # At zero-init, ocean perturbation leaves output unchanged
        out_f_zero_oc = m_film(xw, xe, xl, se, torch.zeros_like(oc))
        torch.testing.assert_close(out_f, out_f_zero_oc)

    def test_weighted_acc_bounds(self):
        w = compute_area_weights(np.linspace(59.75, 0.25, 120), np.ones((120, 140), dtype=bool))
        x = np.random.default_rng(1).normal(size=(5, len(w)))
        np.testing.assert_allclose(weighted_spatial_acc_series(x, x, w), np.ones(5), atol=1e-6)
        np.testing.assert_allclose(weighted_spatial_acc_series(x, -x, w), -np.ones(5), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
