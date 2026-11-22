"""Shared helpers of fig_coherence_native.py and fig_ssnr_native.py (native-sampling set only).

Input is native_set.load(scan, end) only. Conventions of the native set:
  Q    (8, N, N) physical modes, real space, centred. Each mode carries its power in its norm:
       |Q_m|^2 = lambda_m (eigenvalue of the mode stack), and p_m = lambda_m / sum lambda.
       prepare() rescales the stack so that sum_m |Q_m|^2 = 1, i.e. |Q_m|^2 = p_m.
  dk   aperture-plane pixel (1/A).  The real-space pixel of Q is 1 / (N dk) (FFT duality);
       calib["dr"] is the scan step, not the pixel of Q.
Geometry: q_probe = alpha / lambda with alpha = 2.08 mrad (paper Methods V A) and lambda = native_set.LAM.
The aperture radius in pixels is R = q_probe / dk. The data check it: the area radius of the
retracted-beam disk (|A|^2 > 0.3 max) is measured and reported by aperture_radius_data().
"""
from __future__ import annotations

import numpy as np

import native_set as NS
from common import com_center, to_fourier

ALPHA = 2.08e-3                      # rad, convergence semi-angle (paper Methods V A)
LAM = NS.LAM                         # A, 200 kV
Q_PROBE = ALPHA / LAM                # 1/A


def geometry(d):
    n = d["Q"].shape[-1]
    dk = float(d["dk"])
    return dict(n=n, dk=dk, px_real=1.0 / (n * dk), r_px=Q_PROBE / dk, q_probe=Q_PROBE,
                scan_step=float(d["dr"]))


def prepare(scan, end):
    """COM-centred real-space modes with sum_m |P_m|^2 = 1, plus metadata and the mean OAM."""
    d = NS.load(scan, end)
    Q = d["Q"].astype(np.complex128)
    Q = Q / np.sqrt((np.abs(Q) ** 2).sum())
    ls, pl = NS.oam(d["Q"])
    d = dict(d)
    d["P"] = com_center(Q)
    d["l_mean"] = float((ls * pl).sum())
    d["geom"] = geometry(d)
    return d


def aperture_radius_data(P, level=0.3):
    """Area radius (px) of the aperture-plane disk where the total intensity exceeds level * max."""
    I = (np.abs(to_fourier(P)) ** 2).sum(0)
    return float(np.sqrt((I > level * I.max()).sum() / np.pi))


def label(d):
    if d["role"] == "out":
        return "retracted"
    return f"{d['V']:+.1f} V"


def scans():
    """All scans with both ends, sorted by (area, V); retracted first in each area."""
    return NS.available("ab")
