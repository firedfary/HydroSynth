"""Static Topography & Land-Surface Feature Builder for HydroDiff v3.

Reads the 250 m China DEM (``D:\\DATA\\dem_250m\\dem_250m``, Esri ArcInfo Binary
Grid ``GRID1.2``) using a pure-Python streaming tile decoder (zero external GDAL
or rasterio dependency), verifies global statistics directly against ``sta.adf``,
and combines with ``era5_static_lsm_soil_oro.nc`` (``lsm``, ``slt``, ``z/9.80665``)
to produce two aligned, NaN-free static terrain caches:

  - ``D:\\Hydro_Workspace\\cache\\HydroDiff\\static_terrain_0p5deg.npz`` (120 x 140)
  - ``D:\\Hydro_Workspace\\cache\\HydroDiff\\static_terrain_0p1deg.npz`` (360 x 640)

Channels (10):
  [elev_m, roughness_std_m, slope_dx, slope_dy, slope_mag,
   aspect_sin, aspect_cos, tpi, lsm, slt]
"""

from __future__ import annotations

import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import netCDF4 as nc
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HydroDiff.project_paths import paths

G_STD = 9.80665
R_EARTH = 6_371_000.0
NODATA_I32 = -2147483647

CHANNEL_NAMES: Tuple[str, ...] = (
    "elev_m",
    "roughness_std_m",
    "slope_dx",
    "slope_dy",
    "slope_mag",
    "aspect_sin",
    "aspect_cos",
    "tpi",
    "lsm",
    "slt",
)

HR_OBS_PATH = (
    paths.workspace_root
    / "cache"
    / "U_Net_3D"
    / "station_observations"
    / "hr_observations_ref1994_2010.npz"
)
DEM_DIR = paths.get_raw_data("dem_250m/dem_250m")
ERA5_STATIC_PATH = paths.get_raw_data("era5/reanalyze/Static/era5_static_lsm_soil_oro.nc")
OUT_0P5 = paths.cache_dir / "static_terrain_0p5deg.npz"
OUT_0P1 = paths.cache_dir / "static_terrain_0p1deg.npz"


def _open_nc_safe(path: Path) -> nc.Dataset:
    cwd = os.getcwd()
    try:
        os.chdir(path.parent)
        return nc.Dataset(path.name, "r")
    finally:
        os.chdir(cwd)


def _decode_aig_int_tile(buf: bytes, npix: int, out_buf: np.ndarray) -> bool:
    """Decode one ArcInfo GRID1.2 integer tile body (excluding 2-byte rtile_sz).

    Fills ``out_buf`` (shape ``(npix,)``, int32) in place. Returns ``False`` if
    the entire tile is NODATA so the caller can skip binning in O(1).
    """
    tt = buf[0]
    rmin_sz = buf[1]
    pos = 2
    if rmin_sz == 0:
        nmin = 0
    elif rmin_sz == 1:
        nmin = struct.unpack_from(">b", buf, pos)[0]
        pos += 1
    elif rmin_sz == 2:
        nmin = struct.unpack_from(">h", buf, pos)[0]
        pos += 2
    elif rmin_sz == 4:
        nmin = struct.unpack_from(">i", buf, pos)[0]
        pos += 4
    else:
        raise ValueError(f"Unsupported ArcInfo rmin_size={rmin_sz}")

    if tt == 0x00:
        if nmin == NODATA_I32:
            return False
        out_buf.fill(nmin)
        return True

    p = buf[pos:]
    if tt == 0x04:
        b = np.frombuffer(p, dtype=np.uint8, count=npix // 2)
        out_buf[0::2] = (b >> 4).astype(np.int32) + nmin
        out_buf[1::2] = (b & 0x0F).astype(np.int32) + nmin
        return True
    if tt == 0x08:
        out_buf[:] = np.frombuffer(p, dtype=np.uint8, count=npix).astype(np.int32) + nmin
        return True
    if tt == 0x10:
        out_buf[:] = np.frombuffer(p, dtype=">u2", count=npix).astype(np.int32) + nmin
        return True
    if tt == 0x20:
        vals = np.frombuffer(p, dtype=">i4", count=npix)
        out_buf[:] = np.where(vals == NODATA_I32, NODATA_I32, vals + nmin)
        return True
    if tt == 0x01:
        b = np.frombuffer(p, dtype=np.uint8, count=npix // 8)
        out_buf[:] = np.unpackbits(b).astype(np.int32) + nmin
        return True

    # RLE / sparse formats
    out_buf.fill(NODATA_I32)
    i = 0
    j = 0
    plen = len(p)
    if tt == 0xCF:  # 16-bit RLE with nodata skips
        while j < npix and i < plen:
            m = p[i]
            i += 1
            if m >= 128:
                j += 256 - m
            else:
                vals = np.frombuffer(p, dtype=">u2", count=m, offset=i).astype(np.int32)
                out_buf[j : j + m] = vals + nmin
                i += 2 * m
                j += m
        return True
    if tt == 0xD7:  # 8-bit RLE with nodata skips
        while j < npix and i < plen:
            m = p[i]
            i += 1
            if m >= 128:
                j += 256 - m
            else:
                vals = np.frombuffer(p, dtype=np.uint8, count=m, offset=i).astype(np.int32)
                out_buf[j : j + m] = vals + nmin
                i += m
                j += m
        return True
    if tt == 0xDF:  # 0-bit RLE mask (valid runs carry constant nmin, nodata runs skipped)
        while j < npix and i < plen:
            m = p[i]
            i += 1
            if m >= 128:
                j += 256 - m
            else:
                out_buf[j : j + m] = nmin
                j += m
        return True
    if tt == 0xE0:  # 32-bit RLE with nodata skips
        while j < npix and i < plen:
            m = p[i]
            i += 1
            if m >= 128:
                j += 256 - m
            else:
                vals = np.frombuffer(p, dtype=">i4", count=m, offset=i).astype(np.int32)
                out_buf[j : j + m] = vals + nmin
                i += 4 * m
                j += m
        return True
    if tt == 0xF0:  # 16-bit run-length (count, u16be)
        while j < npix and i + 3 <= plen:
            cnt = p[i]
            val = ((p[i + 1] << 8) | p[i + 2]) + nmin
            i += 3
            out_buf[j : j + cnt] = val
            j += cnt
        return True
    if tt == 0xF8:  # 8-bit run-length (count, u8)
        while j < npix and i + 2 <= plen:
            cnt = p[i]
            val = p[i + 1] + nmin
            i += 2
            out_buf[j : j + cnt] = val
            j += cnt
        return True
    if tt == 0xFC:  # 16-bit-count 8-bit-val or constant-run fallback
        while j < npix and i + 2 <= plen:
            cnt = p[i]
            val = p[i + 1] + nmin
            i += 2
            out_buf[j : j + cnt] = val
            j += cnt
        return True
    raise ValueError(f"Unsupported ArcInfo GRID1.2 tile type: 0x{tt:02x}")


def _aggregate_dem_streaming(
    dem_dir: Path,
    hr_lats: np.ndarray,
    hr_lons: np.ndarray,
    chm_lats: np.ndarray,
    chm_lons: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Stream all DEM tiles once and compute exact mean & std on 0.5° and 0.1° grids."""
    t0 = time.time()
    hdr = (dem_dir / "hdr.adf").read_bytes()
    dx, dy = struct.unpack(">2d", hdr[256:272])
    tiles_x, ntiles_y, tile_w, _, tile_h = struct.unpack(">5i", hdr[288:308])
    llx, lly, urx, ury = struct.unpack(">4d", (dem_dir / "dblbnd.adf").read_bytes()[:32])
    smin, smax, smean, sstd = struct.unpack(">4d", (dem_dir / "sta.adf").read_bytes()[:32])

    ncols = int(round((urx - llx) / dx))
    nrows = int(round((ury - lly) / dy))
    npix = tile_w * tile_h

    # HR 0.5° grid edges (lats descending: 60.0..0.5 -> bin [lat-0.25, lat+0.25])
    hr_h, hr_w = len(hr_lats), len(hr_lons)
    hr_lat_max = float(hr_lats[0]) + 0.25
    hr_lon_min = float(hr_lons[0]) - 0.25

    # CHM 0.1° grid edges (lats ascending: 18.05..53.95 -> bin [lat-0.05, lat+0.05])
    chm_h, chm_w = len(chm_lats), len(chm_lons)
    chm_lat_min = float(chm_lats[0]) - 0.05
    chm_lon_min = float(chm_lons[0]) - 0.05

    # Accumulators (float64 sum, sum2, int64 count)
    hr_sum = np.zeros((hr_h, hr_w), dtype=np.float64)
    hr_sum2 = np.zeros((hr_h, hr_w), dtype=np.float64)
    hr_cnt = np.zeros((hr_h, hr_w), dtype=np.int64)

    chm_sum = np.zeros((chm_h, chm_w), dtype=np.float64)
    chm_sum2 = np.zeros((chm_h, chm_w), dtype=np.float64)
    chm_cnt = np.zeros((chm_h, chm_w), dtype=np.int64)

    # Global verification stats
    g_cnt = 0
    g_sum = 0.0
    g_sum2 = 0.0
    g_min = 1e9
    g_max = -1e9

    idx_bytes = (dem_dir / "w001001x.adf").read_bytes()
    idx_arr = np.frombuffer(idx_bytes, dtype=">i4", offset=100).reshape(ntiles_y, tiles_x, 2)

    # Precompute pixel lon/lat offsets within a tile
    col_off = np.arange(tile_w, dtype=np.int64)
    row_off = np.arange(tile_h, dtype=np.int64)
    tile_buf = np.empty(npix, dtype=np.int32)

    # Load w001001.adf (~450 MB) once into RAM to eliminate ~300k random disk seeks
    raw_all = (dem_dir / "w001001.adf").read_bytes()
    n_nonempty = 0
    for ty in range(ntiles_y):
        r0 = ty * tile_h
        rows_abs = r0 + row_off
        lats_r = ury - (rows_abs + 0.5) * dy
        hr_iy_r = np.floor((hr_lat_max - lats_r) / 0.5).astype(np.int64)
        chm_iy_r = np.floor((lats_r - chm_lat_min) / 0.1).astype(np.int64)
        row_in_grid = rows_abs < nrows

        row_idx = idx_arr[ty]
        for tx in range(tiles_x):
            off_w = int(row_idx[tx, 0])
            sz_w = int(row_idx[tx, 1])
            if sz_w <= 0:
                continue
            byte_off = off_w * 2
            rsz = (raw_all[byte_off] << 8) | raw_all[byte_off + 1]
            has_data = _decode_aig_int_tile(raw_all[byte_off + 2 : byte_off + 2 + rsz * 2], npix, tile_buf)
            if not has_data:
                continue
            n_nonempty += 1

            c0 = tx * tile_w
            cols_abs = c0 + col_off
            col_in_grid = cols_abs < ncols
            tile_2d = tile_buf.reshape(tile_h, tile_w)
            valid = (tile_2d != NODATA_I32) & row_in_grid[:, None] & col_in_grid[None, :]
            if not np.any(valid):
                continue

            vals = tile_2d[valid].astype(np.float64)
            rr, cc = np.nonzero(valid)

            # Global stats
            g_cnt += vals.size
            g_sum += float(vals.sum())
            g_sum2 += float(np.dot(vals, vals))
            vmin = float(vals.min())
            vmax = float(vals.max())
            if vmin < g_min:
                g_min = vmin
            if vmax > g_max:
                g_max = vmax

            lons_c = llx + (cols_abs + 0.5) * dx
            hr_ix = np.floor((lons_c[cc] - hr_lon_min) / 0.5).astype(np.int64)
            hr_iy = hr_iy_r[rr]
            in_hr = (hr_iy >= 0) & (hr_iy < hr_h) & (hr_ix >= 0) & (hr_ix < hr_w)
            if np.any(in_hr):
                flat_hr = hr_iy[in_hr] * hr_w + hr_ix[in_hr]
                v_hr = vals[in_hr]
                np.add.at(hr_cnt.ravel(), flat_hr, 1)
                np.add.at(hr_sum.ravel(), flat_hr, v_hr)
                np.add.at(hr_sum2.ravel(), flat_hr, v_hr * v_hr)

            chm_ix = np.floor((lons_c[cc] - chm_lon_min) / 0.1).astype(np.int64)
            chm_iy = chm_iy_r[rr]
            in_chm = (chm_iy >= 0) & (chm_iy < chm_h) & (chm_ix >= 0) & (chm_ix < chm_w)
            if np.any(in_chm):
                flat_c = chm_iy[in_chm] * chm_w + chm_ix[in_chm]
                v_c = vals[in_chm]
                np.add.at(chm_cnt.ravel(), flat_c, 1)
                np.add.at(chm_sum.ravel(), flat_c, v_c)
                np.add.at(chm_sum2.ravel(), flat_c, v_c * v_c)

    elapsed = time.time() - t0
    calc_mean = g_sum / g_cnt
    calc_std = float(np.sqrt(max(g_sum2 / g_cnt - calc_mean * calc_mean, 0.0)))
    print(
        f"[DEM GRID1.2] Decoded {n_nonempty} non-empty tiles ({g_cnt:,} valid px) in {elapsed:.1f}s\n"
        f"  decoded stats: min={g_min:.1f} max={g_max:.1f} mean={calc_mean:.4f} std={calc_std:.4f}\n"
        f"  sta.adf stats: min={smin:.1f} max={smax:.1f} mean={smean:.4f} std={sstd:.4f}"
    )
    if abs(g_min - smin) > 1.0 or abs(g_max - smax) > 1.0 or abs(calc_mean - smean) > 5.0:
        raise AssertionError(
            f"DEM decoded stats mismatch sta.adf! "
            f"decoded=({g_min},{g_max},{calc_mean:.2f},{calc_std:.2f}) vs sta=({smin},{smax},{smean:.2f},{sstd:.2f})"
        )

    def _finalize(s: np.ndarray, s2: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = c > 0
        mean = np.full(s.shape, np.nan, dtype=np.float32)
        std = np.full(s.shape, np.nan, dtype=np.float32)
        mean[mask] = (s[mask] / c[mask]).astype(np.float32)
        var = np.maximum(s2[mask] / c[mask] - (s[mask] / c[mask]) ** 2, 0.0)
        std[mask] = np.sqrt(var).astype(np.float32)
        return mean, std, c.astype(np.int32)

    hr_mean, hr_std, hr_c = _finalize(hr_sum, hr_sum2, hr_cnt)
    chm_mean, chm_std, chm_c = _finalize(chm_sum, chm_sum2, chm_cnt)
    return {
        "hr_mean": hr_mean,
        "hr_std": hr_std,
        "hr_cnt": hr_c,
        "chm_mean": chm_mean,
        "chm_std": chm_std,
        "chm_cnt": chm_c,
        "global_stats": np.array([g_min, g_max, calc_mean, calc_std], dtype=np.float64),
    }


def _interp_era5_static(
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> Dict[str, np.ndarray]:
    with _open_nc_safe(ERA5_STATIC_PATH) as ds:
        lats_e = np.asarray(ds.variables["latitude"][:], dtype=np.float64)  # 90..-90
        lons_e = np.asarray(ds.variables["longitude"][:], dtype=np.float64)  # 0..359.75
        lsm_e = np.ma.filled(ds.variables["lsm"][0], 0.0).astype(np.float64)
        slt_e = np.ma.filled(ds.variables["slt"][0], 0.0).astype(np.float64)
        z_e = np.ma.filled(ds.variables["z"][0], 0.0).astype(np.float64) / G_STD

    # RegularGridInterpolator requires ascending axes
    if lats_e[0] > lats_e[-1]:
        lats_asc = lats_e[::-1]
        lsm_e = lsm_e[::-1, :]
        slt_e = slt_e[::-1, :]
        z_e = z_e[::-1, :]
    else:
        lats_asc = lats_e

    lon_grid, lat_grid = np.meshgrid(target_lons.astype(np.float64), target_lats.astype(np.float64))
    pts = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=-1)

    out = {}
    for name, arr, method in (
        ("lsm", lsm_e, "linear"),
        ("slt", slt_e, "nearest"),
        ("era5_elev_m", z_e, "linear"),
    ):
        rgi = RegularGridInterpolator((lats_asc, lons_e), arr, method=method, bounds_error=False, fill_value=0.0)
        out[name] = rgi(pts).reshape(len(target_lats), len(target_lons)).astype(np.float32)
    return out


def _build_terrain_tensor(
    dem_mean: np.ndarray,
    dem_std: np.ndarray,
    dem_cnt: np.ndarray,
    era5: Dict[str, np.ndarray],
    lats: np.ndarray,
    lons: np.ndarray,
    tpi_sigma_cells: float,
    label: str,
    china_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    dem_cov = np.isfinite(dem_mean) & (dem_cnt >= 10)
    # Cross-verify DEM vs ERA5 elevation
    cmp_mask = dem_cov & (china_mask if china_mask is not None else (era5["lsm"] > 0.5))
    d_vals = dem_mean[cmp_mask]
    e_vals = era5["era5_elev_m"][cmp_mask]
    corr = float(np.corrcoef(d_vals, e_vals)[0, 1])
    mae = float(np.mean(np.abs(d_vals - e_vals)))
    bias = float(np.mean(d_vals - e_vals))
    print(f"[{label}] DEM vs ERA5 (n={int(cmp_mask.sum())}): corr={corr:.5f}, MAE={mae:.2f} m, bias={bias:+.2f} m")
    if corr <= 0.90:
        raise AssertionError(f"[{label}] DEM vs ERA5 correlation {corr:.4f} <= 0.90!")

    # Merge DEM elevation where well-covered, ERA5 fallback elsewhere (clamped >= -50m for land/0m ocean)
    elev = np.where(dem_cov, dem_mean, np.maximum(era5["era5_elev_m"], 0.0)).astype(np.float32)
    rough = np.where(dem_cov, dem_std, 0.0).astype(np.float32)

    # Physical spherical gradients (m/m, rise/run)
    lat_rad = np.deg2rad(lats.astype(np.float64))
    lon_rad = np.deg2rad(lons.astype(np.float64))
    cos_lat = np.maximum(np.cos(lat_rad), 0.1)
    # np.gradient automatically respects ascending or descending lat_rad!
    slope_dy = (np.gradient(elev.astype(np.float64), lat_rad, axis=0) / R_EARTH).astype(np.float32)
    slope_dx = (np.gradient(elev.astype(np.float64), lon_rad, axis=1) / (R_EARTH * cos_lat[:, None])).astype(np.float32)
    slope_mag = np.sqrt(slope_dx * slope_dx + slope_dy * slope_dy).astype(np.float32)

    flat = slope_mag < 1e-6
    aspect_sin = np.where(flat, 0.0, slope_dy / np.maximum(slope_mag, 1e-6)).astype(np.float32)
    aspect_cos = np.where(flat, 0.0, slope_dx / np.maximum(slope_mag, 1e-6)).astype(np.float32)

    # Topographic Position Index (elev minus local smoothed background)
    tpi = (elev - gaussian_filter(elev.astype(np.float64), sigma=tpi_sigma_cells).astype(np.float32)).astype(np.float32)

    lsm = np.clip(era5["lsm"], 0.0, 1.0).astype(np.float32)
    slt = era5["slt"].astype(np.float32)

    data = np.stack(
        [elev, rough, slope_dx, slope_dy, slope_mag, aspect_sin, aspect_cos, tpi, lsm, slt],
        axis=0,
    ).astype(np.float32)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"[{label}] Non-finite values found in static terrain tensor!")

    metrics = {"corr_vs_era5": corr, "mae_m": mae, "bias_m": bias, "n_cmp": int(cmp_mask.sum())}
    return data, metrics


def main() -> None:
    if not DEM_DIR.exists():
        raise FileNotFoundError(f"DEM directory missing: {DEM_DIR}")
    if not ERA5_STATIC_PATH.exists():
        raise FileNotFoundError(f"ERA5 static file missing: {ERA5_STATIC_PATH}")

    hr_z = np.load(HR_OBS_PATH)
    hr_lats = np.asarray(hr_z["latitudes"], dtype=np.float32)  # 60.0..0.5 (120)
    hr_lons = np.asarray(hr_z["longitudes"], dtype=np.float32)  # 70.0..139.5 (140)
    hr_mask = np.asarray(hr_z["valid_mask"], dtype=bool)

    # CHM_PRE_V2 0.1° grid coordinates (18.05..53.95, 72.05..135.95)
    chm_lats = np.round(np.arange(18.05, 54.0, 0.1), 2).astype(np.float32)
    chm_lons = np.round(np.arange(72.05, 136.0, 0.1), 2).astype(np.float32)
    assert len(chm_lats) == 360 and len(chm_lons) == 640

    print("Streaming 250 m DEM ArcInfo GRID1.2 -> 0.5° (120x140) & 0.1° (360x640) ...")
    agg = _aggregate_dem_streaming(DEM_DIR, hr_lats, hr_lons, chm_lats, chm_lons)

    era5_0p5 = _interp_era5_static(hr_lats, hr_lons)
    era5_0p1 = _interp_era5_static(chm_lats, chm_lons)

    t0p5, m0p5 = _build_terrain_tensor(
        agg["hr_mean"], agg["hr_std"], agg["hr_cnt"], era5_0p5,
        hr_lats, hr_lons, tpi_sigma_cells=2.0, label="0.5deg", china_mask=hr_mask,
    )
    t0p1, m0p1 = _build_terrain_tensor(
        agg["chm_mean"], agg["chm_std"], agg["chm_cnt"], era5_0p1,
        chm_lats, chm_lons, tpi_sigma_cells=5.0, label="0.1deg", china_mask=None,
    )

    OUT_0P5.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_0P5,
        terrain=t0p5,
        dem_pixel_count=agg["hr_cnt"],
        era5_elev_m=era5_0p5["era5_elev_m"],
        lats=hr_lats,
        lons=hr_lons,
        channel_names=np.asarray(CHANNEL_NAMES),
        corr_vs_era5=np.float32(m0p5["corr_vs_era5"]),
        mae_vs_era5_m=np.float32(m0p5["mae_m"]),
        dem_global_stats=agg["global_stats"],
    )
    np.savez_compressed(
        OUT_0P1,
        terrain=t0p1,
        dem_pixel_count=agg["chm_cnt"],
        era5_elev_m=era5_0p1["era5_elev_m"],
        lats=chm_lats,
        lons=chm_lons,
        channel_names=np.asarray(CHANNEL_NAMES),
        corr_vs_era5=np.float32(m0p1["corr_vs_era5"]),
        mae_vs_era5_m=np.float32(m0p1["mae_m"]),
        dem_global_stats=agg["global_stats"],
    )

    for label, p, arr in (("0.5deg", OUT_0P5, t0p5), ("0.1deg", OUT_0P1, t0p1)):
        print(f"Saved {label}: {p} ({p.stat().st_size / 1e6:.2f} MB) shape={arr.shape}")
        for ci, name in enumerate(CHANNEL_NAMES):
            print(f"  {ci:2d} {name:16s}: min={arr[ci].min():10.4f} max={arr[ci].max():10.4f} mean={arr[ci].mean():10.4f}")


if __name__ == "__main__":
    main()
