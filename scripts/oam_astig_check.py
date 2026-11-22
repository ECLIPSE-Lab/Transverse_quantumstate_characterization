"""Effect of removing the fitted two-fold astigmatism on the corrected OAM sorter (diagnostic, not used by figures).

For every native scan and end: fit one common phase c1 r^2 + a (x^2 - y^2) + 2 b x y + tilt to all modes in the
aperture plane (native_set.fit_quadratic), remove only the astigmatism term (a, b), and sort again with
native_set.oam / oam_rho (astig=False: before; astig=True, the default since 21 Nov 2026: after). A phase common to all modes leaves the mode powers and the purity unchanged.
Reports <l>, the OAM width and the checkerboard ratio |rho_{l,l+-2}| / |rho_{l,l+-1}| (mean over |l - l_dom| <= 8)
before and after. Writes figures/data/oam_astig_check.csv.

Run:  CUDA_VISIBLE_DEVICES="" python oam_astig_check.py
"""
import csv
import os

import numpy as np

import native_set as ns
from native_set import fit_quadratic

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "typst", "figures", "data", "oam_astig_check.csv")


def stats(Q, astig):
    ls, pl = ns.oam(Q, astig=astig); _, rho = ns.oam_rho(Q, astig=astig)
    m = float((ls * pl).sum()); w = float(np.sqrt(max((ls ** 2 * pl).sum() - m ** 2, 0)))
    i0 = int(np.argmax(pl)); R = np.abs(rho); idx = [i for i in range(len(ls)) if abs(i - i0) <= 8]
    d1 = np.mean([R[i, i + s] for i in idx for s in (-1, 1)])
    d2 = np.mean([R[i, i + s] for i in idx for s in (-2, 2)])
    return m, w, float(d2 / d1), float(pl[i0])


rows = []
for s in ns.available("ab"):
    for e in "ab":
        d = ns.load(s, e)
        coef, _, _ = fit_quadratic(ns.aperture(d["Q"]), d["p"])
        b, c = stats(d["Q"], False), stats(d["Q"], True)      # before / after (native_set.oam default)
        rows.append(dict(scan=s, end=e, area=d["area"], V=d["V"], role=d["role"],
                         a=coef[1], b=coef[2], l0=b[0], l1=c[0], w0=b[1], w1=c[1], cb0=b[2], cb1=c[2], Pd0=b[3], Pd1=c[3]))
        r = rows[-1]
        print(f"{s}{e} V {r['V']} <l> {r['l0']:+7.2f} -> {r['l1']:+7.2f}  width {r['w0']:5.2f} -> {r['w1']:5.2f}  "
              f"checker {r['cb0']:.2f} -> {r['cb1']:.2f}  P_dom {r['Pd0']:.3f} -> {r['Pd1']:.3f}", flush=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(OUT)
