"""Sensitivity of the mean OAM to the sorting centre (native-sampling reconstructions, scripts/native_set.py).

Sorting centres compared, all in the aperture plane:
  centroid   intensity centroid of sum_m |A_m|^2 (native_set.oam, and the default of scatterem oam_spectrum)
  aperture   centre of a circle fitted to the aperture rim (optical axis); azimuths in the needle shadow are excluded
and an offset grid of +-2 aperture pixels about the centroid.

Moving the sorting axis by dk changes the mean OAM by an extrinsic term. In aperture and real-space pixels of an
N-pixel grid, with x the real-space intensity centroid relative to the real-space origin (grid centre),
  <l>(k_c) = <l>_intr + (2 pi / N) [ (<k> - k_c) x <x> ]_z ,
so <l> does not depend on k_c when k_c = <k> (centroid axis), or when the real-space centroid is at the origin
(translation gauge fixed). `gauge` rows repeat the scan after scatterem remove_translation_gauge.

Each test runs with the s2.OAM_KW rings (4..39 px, the default of native_set.oam) and with rings to R_FULL = 74 px
(`*_full`), which cover the whole aperture (rim radius 71.3 px on the native grid).
Function `centre_check(scans)` returns a dict for the numbers json; run as a script to print it.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.ndimage import map_coordinates

import native_set as ns

OFF = np.arange(-2, 3)                 # offsets of the sorting centre, aperture pixels (native grid)


def mean_l(Q, centre=None, up=4, l_max=120, r_max=None):
    """<l> of the stack Q; centre (dy, dx) in native aperture pixels relative to the grid centre, None: centroid."""
    from scatterem.diagnostics.metrics import oam_spectrum
    n = Q.shape[-1]
    A, kw = ns._sorter(Q, l_max, up, r_max, False)
    if centre is not None:
        c = (n * up) // 2
        kw["center"] = (c + up * centre[0], c + up * centre[1])
    ls, pl = oam_spectrum(A, **kw)
    ls = np.asarray(ls); pl = np.asarray(pl, float)
    return float((ls * pl).sum() / pl.sum())


def centroids(Q):
    n = Q.shape[-1]; y, x = np.mgrid[:n, :n]
    out = {}
    for name, F in (("real", Q), ("aperture", ns.aperture(Q))):
        Inten = (np.abs(F) ** 2).sum(0)
        out[name] = [float((Inten * y).sum() / Inten.sum() - n // 2), float((Inten * x).sum() / Inten.sum() - n // 2)]
    return out


def aperture_fit(Q, n_az=720):
    """Circle fit to the half-level rim of the aperture intensity; needle-shadow azimuths excluded."""
    J = (np.abs(ns.aperture(Q)) ** 2).sum(0); n = J.shape[0]; c = n // 2
    yy, xx = np.mgrid[:n, :n]; rr = np.hypot(yy - c, xx - c)
    ring = (rr > 30) & (rr < 50) & (J > 0.2 * J.max())
    level = 0.5 * np.median(J[ring])
    th = np.linspace(0, 2 * np.pi, n_az, endpoint=False); r = np.arange(30, n // 2 - 2, 0.25)
    pts = []
    for t in th:
        prof = map_coordinates(J, [c + r * np.sin(t), c + r * np.cos(t)], order=1)
        inside = prof > level
        if inside[: int(20 / 0.25)].mean() < 0.9:    # needle shadow (or no disc) on 30..50 px: skip this azimuth
            continue
        k = np.argmax(~inside[int(20 / 0.25):]) + int(20 / 0.25)   # first sample below half level beyond 50 px
        if k == int(20 / 0.25) or k >= len(r) - 1:
            continue
        f = (prof[k - 1] - level) / (prof[k - 1] - prof[k]); rk = r[k - 1] + 0.25 * f
        pts.append((c + rk * np.sin(t), c + rk * np.cos(t)))
    P = np.array(pts); keep = np.ones(len(P), bool)
    for _ in range(5):
        y, x = P[keep].T
        A = np.c_[2 * y, 2 * x, np.ones_like(y)]; sol, *_ = np.linalg.lstsq(A, y ** 2 + x ** 2, rcond=None)
        cy, cx = sol[:2]; R = np.sqrt(sol[2] + cy ** 2 + cx ** 2)
        res = np.hypot(P[:, 0] - cy, P[:, 1] - cx) - R
        keep = np.abs(res) < max(1.0, 3 * np.std(res[keep]))
    return dict(centre=[float(cy - c), float(cx - c)], radius=float(R), rms=float(np.std(res[keep])),
                n_pts=int(keep.sum()), n_az=n_az)


def rho_at(Q, centre=None, up=4, l_max=120, r_max=ns.R_FULL, gauge=True):
    """(ls, rho) with the sorter of native_set.oam_rho; centre (dy, dx) native aperture px from the grid centre."""
    from scatterem.diagnostics.metrics import oam_density_matrix
    n = Q.shape[-1]
    A, kw = ns._sorter(Q, l_max, up, r_max, gauge)
    if centre is not None:
        c = (n * up) // 2
        kw["center"] = (c + up * centre[0], c + up * centre[1])
    ls, rho = oam_density_matrix(A, **kw)
    return np.asarray(ls), np.asarray(rho)


def _g(rho, i, j):
    return float(abs(rho[i, j]) / np.sqrt(rho[i, i].real * rho[j, j].real))


def g_check(Q, up=4, r_max=ns.R_FULL, gauge=True):
    """g (dominant channel i, more-populated neighbour j) and the next pair (j, j + (j - i)) at the centroid, and g over
    centre offsets of +-1, +-2 px along y and x and on the full +-2 px grid. The centroid is that of the stack the
    sorter sees (after the gauge fix)."""
    from scatterem.diagnostics.metrics import adjacent_coherence, remove_translation_gauge
    F = np.asarray(remove_translation_gauge(Q)) if gauge else Q
    c0 = centroids(F)["aperture"]
    ls, rho = rho_at(Q, None, up, r_max=r_max, gauge=gauge)
    g, i, j = adjacent_coherence(rho); k = j + (j - i); z = int(np.where(ls == 0)[0][0])
    out = dict(g=g, l_i=int(ls[i]), l_j=int(ls[j]), P_i=float(rho[i, i].real), P_j=float(rho[j, j].real),
               abs_rho_ij=float(abs(rho[i, j])), g_next=_g(rho, j, k), l_next=[int(ls[j]), int(ls[k])],
               rho00=float(rho[z, z].real), rho11=float(rho[z + 1, z + 1].real), rho_m1m1=float(rho[z - 1, z - 1].real),
               abs_rho01=float(abs(rho[z, z + 1])), abs_rho0m1=float(abs(rho[z, z - 1])),
               g01=_g(rho, z, z + 1), g0m1=_g(rho, z, z - 1), g12=_g(rho, z + 1, z + 2), g_m1m2=_g(rho, z - 1, z - 2))
    axis, grid = {}, np.zeros((len(OFF), len(OFF)))
    for a_, dy in enumerate(OFF):
        for b_, dx in enumerate(OFF):
            _, r = rho_at(Q, (c0[0] + dy, c0[1] + dx), up, r_max=r_max, gauge=gauge)
            grid[a_, b_] = adjacent_coherence(r)[0]
    for d in OFF:
        axis[f"dy{d:+d}"] = float(grid[list(OFF).index(d), 2]); axis[f"dx{d:+d}"] = float(grid[2, list(OFF).index(d)])
    out.update(g_axis=axis, g_grid_pm2=grid.tolist(), g_range_pm1=[float(grid[1:4, 1:4].min()), float(grid[1:4, 1:4].max())],
               g_range_pm2=[float(grid.min()), float(grid.max())])
    return out


def check_state(Q, up=4):
    from scatterem.diagnostics.metrics import remove_translation_gauge
    cen = centroids(Q); ap = aperture_fit(Q); N = Q.shape[-1]
    res = dict(real_centroid=cen["real"], aperture_centroid=cen["aperture"], aperture_fit=ap)
    G = np.asarray(remove_translation_gauge(Q))
    for tag, F, rm in (("raw", Q, None), ("gauge", G, None), ("raw_full", Q, ns.R_FULL), ("gauge_full", G, ns.R_FULL)):
        c0 = centroids(F)["aperture"]
        grid = np.array([[mean_l(F, (c0[0] + dy, c0[1] + dx), up, r_max=rm) for dx in OFF] for dy in OFF])
        dY, dX = np.meshgrid(OFF, OFF, indexing="ij")
        A = np.c_[dY.ravel(), dX.ravel(), np.ones(dY.size)]; coef, *_ = np.linalg.lstsq(A, grid.ravel(), rcond=None)
        xr = centroids(F)["real"]
        # prediction (first order; holds only when the rings cover the whole aperture): <l>(k_c) - <l>(<k>) = (2 pi/N) [ (<k> - k_c) x <x> ]_z, (y, x) axes, z = y x x
        pred = (2 * np.pi / N) * np.array([xr[1], -xr[0]]) * -1.0
        res[tag] = dict(r_max=rm if rm else 39.0, centroid=mean_l(F, None, up, r_max=rm), centroid_up1=mean_l(F, None, 1, r_max=rm),
                        aperture=mean_l(F, tuple(ap["centre"]), up, r_max=rm),
                        aperture_up1=mean_l(F, tuple(ap["centre"]), 1, r_max=rm),
                        grid_pm2=grid.tolist(), grad_per_px=[float(coef[0]), float(coef[1])],
                        grad_pred_per_px=[float(pred[0]), float(pred[1])],
                        range_pm2=[float(grid.min()), float(grid.max())], real_centroid=xr)
    try:
        import sys
        if ns.CODE not in sys.path:
            sys.path.insert(0, ns.CODE)
        import stage2_fast as s2
        from scatterem.diagnostics.metrics import remove_probe_gauges
        G = np.asarray(remove_probe_gauges(Q))
        ls, pl = s2.oam_spectrum(G)
        res["production"] = float((ls * pl).sum() / pl.sum())       # gauges removed, centroid, no interpolation, |l|<=30
    except Exception as e:                                            # noqa: BLE001
        res["production"] = repr(e)
    res["g_full"] = g_check(Q, up)                                      # default sorter of native_set
    res["g_old_window"] = g_check(Q, up, r_max=None, gauge=False)      # rings 4..39 px, raw modes
    return res


def centre_check(scans=None, ends="ab"):
    if scans is None:
        av = ns.available(ends)
        pick = {}
        for s in av:
            S = ns.SCANS[s]
            key = (S["area"], S["role"] if S["role"] != "vortex" else ("+1" if S["V"] == 1.0 else "-1" if S["V"] == -1.0 else None))
            if key[1] is not None:
                pick[key] = s
        scans = sorted(pick.values(), key=lambda s: (ns.SCANS[s]["area"], -99 if ns.SCANS[s]["V"] is None else ns.SCANS[s]["V"]))
    out = {}
    for s in scans:
        for e in ends:
            d = ns.load(s, e); r = check_state(d["Q"])
            r.update(area=d["area"], V=d["V"], role=d["role"])
            out[f"{s}{e}"] = r
            for t in ("raw_full", "gauge_full"):
                q = r[t]
                print(f"   {t}: centroid {q['centroid']:+.2f} aperture {q['aperture']:+.2f} "
                      f"grid {q['range_pm2'][0]:+.2f}..{q['range_pm2'][1]:+.2f} grad {np.round(q['grad_per_px'], 3)} "
                      f"pred {np.round(q['grad_pred_per_px'], 3)}", flush=True)
            for t in ("g_full", "g_old_window"):
                q = r[t]
                print(f"   {t}: g {q['g']:.3f} (l {q['l_i']},{q['l_j']}; P {q['P_i']:.3f},{q['P_j']:.3f}; |rho_ij| {q['abs_rho_ij']:.4f}) "
                      f"next {q['l_next']} {q['g_next']:.3f} | rho00 {q['rho00']:.4f} rho11 {q['rho11']:.4f} rho-1-1 {q['rho_m1m1']:.4f} "
                      f"|rho01| {q['abs_rho01']:.4f} |rho0-1| {q['abs_rho0m1']:.4f} g01 {q['g01']:.3f} g0-1 {q['g0m1']:.3f} "
                      f"g12 {q['g12']:.3f} g-1-2 {q['g_m1m2']:.3f} | +-1px {np.round(q['g_range_pm1'], 3)} "
                      f"+-2px {np.round(q['g_range_pm2'], 3)} axis {dict((k_, round(v_, 3)) for k_, v_ in q['g_axis'].items())}",
                      flush=True)
            print(f"{s}{e} V {d['V']}: centroid {r['raw']['centroid']:+.2f} (up1 {r['raw']['centroid_up1']:+.2f}) "
                  f"aperture {r['raw']['aperture']:+.2f} (up1 {r['raw']['aperture_up1']:+.2f}) "
                  f"grid {r['raw']['range_pm2'][0]:+.2f}..{r['raw']['range_pm2'][1]:+.2f} grad {np.round(r['raw']['grad_per_px'], 3)} "
                  f"pred {np.round(r['raw']['grad_pred_per_px'], 3)} | gauge: centroid {r['gauge']['centroid']:+.2f} "
                  f"aperture {r['gauge']['aperture']:+.2f} grid {r['gauge']['range_pm2'][0]:+.2f}..{r['gauge']['range_pm2'][1]:+.2f} "
                  f"| production {r['production'] if isinstance(r['production'], str) else round(r['production'], 2)} "
                  f"| ap fit {np.round(r['aperture_fit']['centre'], 2)} R {r['aperture_fit']['radius']:.1f} "
                  f"rms {r['aperture_fit']['rms']:.2f} ap centroid {np.round(r['aperture_centroid'], 2)} "
                  f"real centroid {np.round(r['real_centroid'], 2)}", flush=True)
    return out


if __name__ == "__main__":
    print(json.dumps(centre_check(), indent=1)[:2000])
