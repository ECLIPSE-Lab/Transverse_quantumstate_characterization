"""Native-sampling reconstructions of the 15 Nov 2026 scans: the only input of the revised Results figures.

Native runs (CONTROLS.md, Z39-Z41): 192 x 192 detector pixels, model far field on a 288 grid, all 512 x 512 positions,
probe masked in the needle shadow (CHOP_MASK=1), two ends per scan (a: one-mode start, b: direct nine-mode start).
  z39: +0.4 .. +1.0 V on areas 2 and 3          z40: 0 V (device in) and device retracted
  z41: -0.4 .. -1.0 V on areas 2 and 3 (added when the runs exist)
The 2 x 2-binned runs (z35a) and the first data set are not used: their purity is not supported (Z20, Z36, Z41).

Environment
  NPZ   folder with fast_<scan>_accurate_<run><end>.npz   (default ~/scratch/mems_15nov/probes/npz)
  CODE  fast_probe work copy, for the corrected OAM sorter  (default ~/scratch/mems_13nov/research/fast_probe)

API
  SCANS                     scan -> dict(area, V, role)   role: "vortex", "zero" (0 V, device in), "out" (retracted)
  available(ends="ab")      scans whose npz exist for all requested ends, sorted by (area, V)
  load(scan, end="a")       dict(Q physical modes (n, 288, 288) orthogonal, sorted, |Q_m|^2 proportional to p_m, p powers (sum 1),
                            purity, obj complex object, dr real-space pixel (A), dk aperture pixel (1/A), path)
  aperture(Q), realspace(A) centred FFT pair (aperture plane <-> specimen plane)
  oam(Q, l_max=120, up=4, r_max=R_FULL, gauge=True)
                            corrected sorter: aperture intensity centroid, 4x Fourier interpolation, rings to R_FULL
                            (whole aperture), translation gauge fixed: (ls, P_l). Old window: r_max=None, gauge=False
  oam_rho(Q, ...)           same sampling, OAM density matrix (paper eq. oamrho): (ls, rho_ll'), diag(rho) = P_l
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

NPZ = os.environ.get("NPZ", os.path.expanduser("~/scratch/mems_15nov/probes/npz"))
CODE = os.environ.get("CODE", os.path.expanduser("~/scratch/mems_13nov/research/fast_probe"))
LAM = 0.025079                          # Angstrom, 200 kV
RUN = {"vortex+": "z39", "vortex-": "z41", "zero": "z40", "out": "z40"}

# sweep_log.csv of 2026-11-15_vortex (E_sweeps = area 2, E_sweeps_block2 = area 3); device retracted: 1068, 1096
SCANS = {
    1068: dict(area=2, V=None, role="out"), 1096: dict(area=3, V=None, role="out"),
    1087: dict(area=2, V=0.0, role="zero"), 1118: dict(area=3, V=0.0, role="zero"),
    1082: dict(area=2, V=0.4, role="vortex"), 1072: dict(area=2, V=0.6, role="vortex"),
    1085: dict(area=2, V=0.8, role="vortex"), 1074: dict(area=2, V=1.0, role="vortex"),
    1106: dict(area=3, V=0.4, role="vortex"), 1110: dict(area=3, V=0.6, role="vortex"),
    1107: dict(area=3, V=0.8, role="vortex"), 1105: dict(area=3, V=1.0, role="vortex"),
    1073: dict(area=2, V=-0.4, role="vortex"), 1078: dict(area=2, V=-0.6, role="vortex"),
    1081: dict(area=2, V=-0.8, role="vortex"), 1075: dict(area=2, V=-1.0, role="vortex"),
    1112: dict(area=3, V=-0.4, role="vortex"), 1103: dict(area=3, V=-0.6, role="vortex"),
    1111: dict(area=3, V=-0.8, role="vortex"), 1116: dict(area=3, V=-1.0, role="vortex"),
}


def _run(scan):
    s = SCANS[scan]
    if s["role"] != "vortex":
        return RUN[s["role"]]
    return RUN["vortex+" if s["V"] > 0 else "vortex-"]


def path(scan, end="a"):
    return os.path.join(NPZ, f"fast_{scan}_accurate_{_run(scan)}{end}.npz")


def available(ends="ab"):
    ok = [s for s in SCANS if all(os.path.exists(path(s, e)) for e in ends)]
    return sorted(ok, key=lambda s: (SCANS[s]["area"], -99 if SCANS[s]["V"] is None else SCANS[s]["V"]))


def physical(P, n):
    """Orthogonal physical modes (each carries its power in its norm) (eigenmodes of the mode stack), sorted by power; the junk mode is dropped."""
    F = P[:n].reshape(n, -1).astype(np.complex128)
    lam, U = np.linalg.eigh(F @ F.conj().T); lam, U = lam[::-1], U[:, ::-1]
    Q = (U.conj().T @ F).reshape(n, *P.shape[-2:])
    return Q, lam / lam.sum()


def load(scan, end="a"):
    f = path(scan, end); z = np.load(f, allow_pickle=True)
    Q, p = physical(z["probe"][:, 0], len(z["mode_powers"]))
    cal = json.loads(str(z["calib"]))
    return dict(Q=Q, p=p, purity=float((p ** 2).sum()), obj=z["object"][0, 0], dr=cal["dr"], dk=cal["dk"],
                calib=cal, path=f, scan=scan, end=end, **SCANS[scan])


def aperture(Q):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(Q, axes=(-2, -1))), axes=(-2, -1))


def realspace(A):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(A, axes=(-2, -1))), axes=(-2, -1))


def fit_quadratic(A, w_modes):
    """Common phase chi = c1 r^2 + a (x^2 - y^2) + 2 b x y + tx x + ty y; returns (coef, grids, n_iter)."""
    n = A.shape[-1]; I = (np.abs(A) ** 2 * w_modes[:, None, None]).sum(0)
    yy, xx = np.mgrid[:n, :n].astype(float)
    cy, cx = (yy * I).sum() / I.sum(), (xx * I).sum() / I.sum(); y, x = yy - cy, xx - cx
    coef = np.zeros(5); B = A.copy()
    for it in range(1, 9):
        rows, rhs, wts = [], [], []
        amp = np.abs(B); thr = 0.05 * amp[0].max()
        for axis in (1, 0):                                  # x (columns), then y (rows)
            sl1 = (slice(None), slice(None), slice(1, None)) if axis == 1 else (slice(None), slice(1, None), slice(None))
            sl0 = (slice(None), slice(None), slice(None, -1)) if axis == 1 else (slice(None), slice(None, -1), slice(None))
            g = np.angle(B[sl1] * np.conj(B[sl0])); w = amp[sl1] * amp[sl0]
            xm = 0.5 * (x[sl1[1:]] + x[sl0[1:]]); ym = 0.5 * (y[sl1[1:]] + y[sl0[1:]])
            ok = (amp[sl1] > thr) & (amp[sl0] > thr) & (np.hypot(xm, ym) > 10)
            for m in range(B.shape[0]):
                k = ok[m]
                if not k.any():
                    continue
                X, Y = xm[k], ym[k]
                if axis == 1:   # d chi / dx = 2 c1 x + 2 a x + 2 b y + tx
                    D = np.c_[2 * X, 2 * X, 2 * Y, np.ones_like(X), np.zeros_like(X)]
                else:           # d chi / dy = 2 c1 y - 2 a y + 2 b x + ty
                    D = np.c_[2 * Y, -2 * Y, 2 * X, np.zeros_like(X), np.ones_like(X)]
                rows.append(D); rhs.append(g[m][k]); wts.append(w[m][k] * w_modes[m])
        D = np.concatenate(rows); r = np.concatenate(rhs); sw = np.sqrt(np.concatenate(wts))
        d = np.linalg.lstsq(D * sw[:, None], r * sw, rcond=None)[0]
        coef += d
        B = A * np.exp(-1j * (coef[0] * (x ** 2 + y ** 2) + coef[1] * (x ** 2 - y ** 2) + 2 * coef[2] * x * y
                              + coef[3] * x + coef[4] * y))
        if np.max(np.abs(d[:3])) * (n / 4) ** 2 < 0.05:      # < 0.05 rad change at a radius of n/4
            break
    return coef, (x, y), it


def remove_astigmatism(Q):
    """Remove the two-fold astigmatism common to all modes (fit_quadratic in the aperture plane; a (x^2 - y^2) + 2 b x y).

    The device adds about 1 um of A1 (0.01-0.03 um with the device retracted); its cos 2phi phase couples l to l +- 2.
    Defocus and tilt are fitted with it but not removed (a radial phase does not change P_l about the axis; the tilt is
    the translation gauge). A phase common to all modes leaves the mode powers and the purity unchanged.
    """
    A = aperture(Q); w = (np.abs(Q) ** 2).sum(axis=(-2, -1)); w = w / w.sum()
    coef, (x, y), _ = fit_quadratic(A, w)
    return realspace(A * np.exp(-1j * (coef[1] * (x ** 2 - y ** 2) + 2 * coef[2] * x * y)))


N_THETA = 2048                         # azimuthal samples per ring: 256 aliased the outer rings (sd ~12 % high; check 1 Dec 2026)
R_FULL = 74.0                          # aperture-plane radius (native px) that covers the whole aperture (rim fit R = 71.3 px)


def _sorter(Q, l_max, up, r_max, gauge, astig=True):
    """Aperture-plane stack and oam_spectrum keywords of the corrected sorter (see oam)."""
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    os.environ.setdefault("FLIP_K", "1")
    import stage2_fast as s2
    from scatterem.diagnostics.metrics import remove_translation_gauge, to_aperture_plane
    if astig:
        Q = remove_astigmatism(np.asarray(Q))
    if gauge:
        Q = np.asarray(remove_translation_gauge(Q))
    if up > 1:
        n = Q.shape[-1]; pad = (n * up - n) // 2
        Q = np.pad(Q, ((0, 0), (pad, pad), (pad, pad)))
    kw = dict(s2.OAM_KW, l_max=l_max)
    if r_max is not None:                      # rings 1 px apart from r_min to r_max
        kw["r_max"] = float(r_max); kw["n_r"] = int(round(r_max - kw["r_min"])) + 1
    kw["r_min"] *= up; kw["r_max"] *= up
    kw["n_theta"] = N_THETA
    return to_aperture_plane(Q), kw


def oam(Q, l_max=120, up=4, r_max=R_FULL, gauge=True, astig=True):
    """Corrected sorter of the response (scripts/oam_512.py): (ls, P_l) over |l| <= l_max.

    Default (the one sorter of all figures): aperture intensity centroid as axis, up-x Fourier interpolation, rings
    1 px apart from 4 px to R_FULL = 74 px, N_THETA = 2048 samples per ring (the whole aperture; rim radius 71.3 px on the native grid), and the
    translation gauge fixed first (real-space intensity centroid moved to the grid centre, remove_translation_gauge).
    astig=True (default) first removes the two-fold astigmatism common to all modes (remove_astigmatism).
    Old window, for comparison only: r_max=None, gauge=False (s2.OAM_KW rings 4..39 px: inner 55% of the radius).
    """
    from scatterem.diagnostics.metrics import oam_spectrum
    A, kw = _sorter(Q, l_max, up, r_max, gauge, astig)
    ls, pl = oam_spectrum(A, **kw)
    ls = np.asarray(ls); pl = np.asarray(pl, float)
    return ls, pl / pl.sum()


def oam_rho(Q, l_max=120, up=4, r_max=R_FULL, gauge=True, astig=True):
    """OAM density matrix rho_ll' over all modes with the sampling of oam() (same axis, interpolation, rings, gauge).

    rho_ll' = sum_m sum_r r c_l^m(r) conj(c_l'^m(r)) / trace over |l| <= l_max; its diagonal is oam()'s P_l.
    """
    from scatterem.diagnostics.metrics import oam_density_matrix
    A, kw = _sorter(Q, l_max, up, r_max, gauge, astig)
    ls, rho = oam_density_matrix(A, **kw)
    return np.asarray(ls), np.asarray(rho)


if __name__ == "__main__":
    for s in available():
        a, b = load(s, "a"), load(s, "b")
        print(s, a["area"], a["V"], a["role"], f"purity {a['purity']:.3f} / {b['purity']:.3f}", a["Q"].shape, a["obj"].shape)
