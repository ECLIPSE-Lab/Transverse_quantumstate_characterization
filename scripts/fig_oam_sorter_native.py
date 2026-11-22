"""Virtual OAM sorting of the native-sampling reconstructions (revised data, scripts/native_set.py only).

For every scan in native_set.available() and both ends (a, b) the eight physical modes go through the corrected
sorter: two-fold astigmatism common to all modes removed (native_set.remove_astigmatism), aperture intensity centroid
as sorting axis, 4x Fourier interpolation, |l| <= 120, rings of s2.OAM_KW.
native_set.oam gives P_l and native_set.oam_rho gives rho_ll' with the same sampling; diag(rho) = P_l is asserted.
Plotted values are the mean of the two ends; error bars show the two ends (half their difference).

  a  P_l against the electrode voltage for the selected area (retracted device as the first row)
  b  representative spectra
  c  <l> against the voltage with a line fit (device-in states); crosses: device retracted;
     open symbols: dominant channel argmax_l P_l
  d  |rho_ll'| for representative states (window about the dominant channel)

Writes figures/fig_oam_sorter_native.png (300 dpi) / .pdf, figures/oam_sorter_native_numbers.json,
figures/data/oam_sorter_native.csv (per scan and end) and figures/data/oam_sorter_native_spectra.csv.

Run:  CUDA_VISIBLE_DEVICES="" python fig_oam_sorter_native.py      (NPZ, CODE: see native_set.py)
      AREA=3 ...            specimen area 3 (SI): outputs *_area3.*; default AREA=2 (main text, current names)
      OAM_SORTER=s2 ...     old window (rings 4..39 px, no gauge fixing), for comparison only; outputs *_s2.*
The numbers json also holds the <l> fits of the other ring choice and the sorting-centre check (scripts/oam_centre.py).
"""
from __future__ import annotations

import csv
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scatterem.diagnostics.metrics import adjacent_coherence  # noqa: E402
from scatterem.vis import colormap_for_role  # noqa: E402

import native_set as ns  # noqa: E402
import oam_centre  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "typst", "figures")
DATA = os.path.join(FIG, "data")
L_MAX, UP = 120, 4
L_SHOW = (-55, 50)                     # l window of the heat maps and spectra
HALF = 12                              # half width of the rho window about the dominant channel
AREA = int(os.environ.get("AREA", "2"))   # specimen area: 2 = main text (current file names), 3 = SI (*_area3)
REP_AREA = AREA
# sorter: "full" = native_set defaults (rings 4..R_FULL px, translation gauge fixed); "s2" = old window (4..39 px, raw)
SORTER = os.environ.get("OAM_SORTER", "full")
SUF = ("" if SORTER == "full" else "_" + SORTER) + ("" if AREA == 2 else f"_area{AREA}")
SKW = dict(r_max=ns.R_FULL, gauge=True) if SORTER == "full" else dict(r_max=None, gauge=False)
C = {2: "#1b6ca8", 3: "#c05a00"}
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 6, "pdf.fonttype": 42})


def analyse(scan, end):
    d = ns.load(scan, end)
    ls, pl = ns.oam(d["Q"], l_max=L_MAX, up=UP, **SKW)
    ls2, rho = ns.oam_rho(d["Q"], l_max=L_MAX, up=UP, **SKW)
    assert np.array_equal(ls, ls2)
    err = float(np.abs(np.diag(rho).real - pl).max())
    assert err < 1e-6, f"{scan}{end}: diag(rho) differs from P_l by {err:.2e}"
    m = float((ls * pl).sum()); w = float(np.sqrt(max((ls ** 2 * pl).sum() - m ** 2, 0.0)))
    g, i0, j = adjacent_coherence(rho)
    alt = dict(r_max=None, gauge=False) if SORTER == "full" else dict(r_max=ns.R_FULL, gauge=True)
    la, pa = ns.oam(d["Q"], l_max=L_MAX, up=UP, **alt)
    return dict(scan=scan, end=end, mean_l_alt=float((la * pa).sum()), area=d["area"], V=d["V"], role=d["role"], purity=d["purity"], p0=float(d["p"][0]),
                mean_l=m, width=w, l_dom=int(ls[i0]), P_dom=float(pl[i0]), l_nb=int(ls[j]), g=float(g),
                diag_err=err), ls, pl, rho


scans = [s for s in ns.available("ab") if ns.SCANS[s]["area"] == AREA]
# FIG_ONLY=1 redraws the figure from the cache of the last full run (no sorting, no numbers, no centre check)
CACHE = os.path.join(os.environ.get("CACHE_DIR", os.path.expanduser("~/scratch/mems_15nov/cache")), f"oam_sorter_native{SUF}.pkl")
FIG_ONLY = os.environ.get("FIG_ONLY") == "1"
D_WIN = os.environ.get("D_WIN", "common")   # panel d window: "dominant" (+-HALF about <l>) or "common" (L_SHOW for all states)
D_MODE = os.environ.get("D_MODE", "complex")      # panel d: "abs" (|rho|, mean of ends) or "complex" (hue = phase, end a)
PREVIEW = os.environ.get("PREVIEW", "")       # non-empty: write only the figure, to this path
R, P, RHO = {}, {}, {}
if FIG_ONLY:
    import pickle
    R, P, RHO, ls = pickle.load(open(CACHE, "rb"))
for s in ([] if FIG_ONLY else scans):
    for e in "ab":
        r, ls, pl, rho = analyse(s, e)
        R[s, e] = r; P[s, e] = pl
        RHO[s, e] = rho
        print(f"{s}{e} area {r['area']} V {r['V']} {r['role']:6s} purity {r['purity']:.3f}  <l> {r['mean_l']:+7.2f}  "
              f"width {r['width']:5.2f}  l_dom {r['l_dom']:+3d} P_dom {r['P_dom']:.3f}  g {r['g']:.3f}  "
              f"diag err {r['diag_err']:.1e}", flush=True)


if not FIG_ONLY:
    import pickle
    os.makedirs(os.path.dirname(CACHE), exist_ok=True); pickle.dump((R, P, RHO, ls), open(CACHE, "wb"))


def both(s, k):
    a, b = R[s, "a"][k], R[s, "b"][k]
    return 0.5 * (a + b), 0.5 * abs(a - b)


def Vplot(s):
    return 0.0 if ns.SCANS[s]["V"] is None else ns.SCANS[s]["V"]


areas = sorted({ns.SCANS[s]["area"] for s in scans})

# ---- line fits of <l> (mean of ends) against V, device-in states only
fits = {}
for ar in areas:
    sel = [s for s in scans if ns.SCANS[s]["area"] == ar and ns.SCANS[s]["role"] != "out"]
    x = np.array([ns.SCANS[s]["V"] for s in sel])
    f = {}
    for tag, ys in (("mean", [both(s, "mean_l")[0] for s in sel]),
                    ("a", [R[s, "a"]["mean_l"] for s in sel]), ("b", [R[s, "b"]["mean_l"] for s in sel])):
        y = np.array(ys); A = np.c_[x, np.ones_like(x)]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ coef
        se = np.sqrt((res ** 2).sum() / max(len(x) - 2, 1) * np.linalg.inv(A.T @ A).diagonal())
        f[tag] = dict(gain=float(coef[0]), gain_err=float(se[0]), offset=float(coef[1]), offset_err=float(se[1]),
                      rms=float(np.sqrt((res ** 2).mean())))
    fits[ar] = dict(**f["mean"], n=len(sel), V_range=[float(x.min()), float(x.max())],
                    gain_end_a=f["a"]["gain"], gain_end_b=f["b"]["gain"],
                    retracted_mean_l=[both(s, "mean_l")[0] for s in scans
                                      if ns.SCANS[s]["area"] == ar and ns.SCANS[s]["role"] == "out"])

# ---- figure
cm = colormap_for_role("intensity").cmap
lsel = (ls >= L_SHOW[0]) & (ls <= L_SHOW[1]); lax = ls[lsel]
fig = plt.figure(figsize=(7.2, 4.35 if D_WIN == "dominant" else 4.1))
outer = fig.add_gridspec(2, 1, height_ratios=[1, 0.95 if D_WIN == "dominant" else 0.8], hspace=0.30, left=0.07, right=0.94, top=0.955, bottom=0.085)
top = outer[0].subgridspec(1, 2, width_ratios=[1.25, 2.1 + 0.2], wspace=0.30)                     # a | (b, c)
bc = top[0, 1].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.14)                          # c has its y axis right

labels = {}
PV = max(0.5 * (P[s, "a"] + P[s, "b"]).max() for s in scans if ns.SCANS[s]["role"] != "out")
for k, ar in enumerate(areas[:1]):
    sel = [s for s in scans if ns.SCANS[s]["area"] == ar and ns.SCANS[s]["role"] != "out"]   # 0 V, then by voltage
    M = np.array([0.5 * (P[s, "a"] + P[s, "b"])[lsel] for s in sel])
    ax = fig.add_subplot(top[0, k])
    im = ax.imshow(M, aspect="auto", origin="lower", cmap=cm, interpolation="nearest", vmin=0, vmax=PV,
                   extent=[lax[0] - 0.5, lax[-1] + 0.5, -0.5, len(sel) - 0.5])
    ax.set_yticks(range(len(sel)))
    ax.set_yticklabels(["0" if ns.SCANS[s]["V"] == 0 else f"{ns.SCANS[s]['V']:+.1f}" for s in sel])
    ax.set_xlabel(r"OAM $l$ ($\hbar$)"); ax.set_xlim(-35.5, 35.5); ax.set_xticks([-35, -20, 0, 20, 35])   # as panel d
    if k == 0:
        ax.set_ylabel("electrode voltage (V)")
    cb = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.03, extend="max"); cb.ax.set_title(r"$P_l$", fontsize=6, pad=7); cb.ax.tick_params(labelsize=5)
    labels.setdefault("a", ax)

# b: representative spectra (area REP_AREA)
rep = [s for s in scans if ns.SCANS[s]["area"] == REP_AREA]
rep = [s for s in rep if ns.SCANS[s]["role"] != "vortex"] + \
      [s for s in rep if ns.SCANS[s]["role"] == "vortex"][::3][:1] + [s for s in rep if ns.SCANS[s]["role"] == "vortex"][-1:]
rep = list(dict.fromkeys(rep))
# order: retracted, then by voltage (0 V between -1.0 and +1.0 V)
rep = sorted(rep, key=lambda s: -99 if ns.SCANS[s]["V"] is None else ns.SCANS[s]["V"])
rc = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(rep)))
ax = fig.add_subplot(bc[0, 0]); labels["b"] = ax
for s, c in zip(rep, rc):
    lab = "device retracted" if ns.SCANS[s]["V"] is None else ("0 V" if ns.SCANS[s]["V"] == 0 else f"{ns.SCANS[s]['V']:+.1f} V")
    ax.plot(lax, 0.5 * (P[s, "a"] + P[s, "b"])[lsel], "-", color=c, lw=0.9, label=lab)
    ax.fill_between(lax, np.minimum(P[s, "a"], P[s, "b"])[lsel], np.maximum(P[s, "a"], P[s, "b"])[lsel], color=c,
                    alpha=0.3, lw=0)
ax.set_xlabel(r"OAM $l$ ($\hbar$)"); ax.set_ylabel(r"$P_l$"); ax.set_xlim(L_SHOW)
ax.legend(frameon=False, handlelength=1.2, loc="upper left")

# c: <l> against V
ax = fig.add_subplot(bc[0, 1]); labels["c"] = ax
ax.yaxis.tick_right(); ax.yaxis.set_label_position("right")
for ar in areas:
    f = fits[ar]; sel = [s for s in scans if ns.SCANS[s]["area"] == ar]
    vin = [s for s in sel if ns.SCANS[s]["role"] != "out"]
    x = np.array([ns.SCANS[s]["V"] for s in vin])
    y, dy = np.array([both(s, "mean_l") for s in vin]).T
    ld = np.array([both(s, "l_dom")[0] for s in vin])
    ax.errorbar(x, y, dy, fmt="o", ms=3, color=C[ar], elinewidth=0.6, capsize=1.2,
                label=r"$\langle l\rangle$")
    ax.plot(x + 0.02 * (ar - 2.5), ld, "s", ms=3, mfc="none", mew=0.6, color=C[ar])
    xv = np.array([x.min() - 0.05, x.max() + 0.05]); ax.plot(xv, f["gain"] * xv + f["offset"], "-", lw=0.8, color=C[ar])
    for s in sel:
        if ns.SCANS[s]["role"] == "out":
            ax.plot(0, both(s, "mean_l")[0], "x", ms=5, mew=0.9, color=C[ar])
ax.plot([], [], "s", ms=3, mfc="none", mew=0.6, color="0.3", label=r"arg max$_l\,P_l$")
ax.plot([], [], "x", ms=4, color="0.3", label="device retracted")
ax.axhline(0, color="0.8", lw=0.5, zorder=0)
ax.set_xlabel("electrode voltage (V)"); ax.set_ylabel(r"$\langle l\rangle$ ($\hbar$)")
ax.legend(frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.2)

# d: |rho_ll'| for representative states of area REP_AREA
sub = (outer[1].subgridspec(1, len(rep), wspace=0.24) if D_WIN == "dominant" else
       outer[1].subgridspec(1, len(rep) + 1, wspace=0.06, width_ratios=[1] * len(rep) + [0.3]))   # legend (flush with c)
# common window: the union of the +-HALF windows of the shown states (D_WIN=common)
_c = [int(round(both(s, "mean_l")[0])) for s in rep]
LW = int(os.environ.get("D_LW", "35"))                                            # symmetric common window +-LW
dsel = (ls >= -LW) & (ls <= LW); dax = ls[dsel]
DTICKS = np.array([-LW, -20, 0, 20, LW])                                           # same ticks on l and l', edges included
mats = []
for s in rep:
    c0 = int(round(both(s, "mean_l")[0])); i0 = int(np.where(ls == c0)[0][0])
    win = np.arange(i0 - HALF, i0 + HALF + 1) if D_WIN == "dominant" else np.flatnonzero(dsel)
    if D_MODE == "complex":
        m = RHO[s, "a"][np.ix_(win, win)]; m = m / np.abs(m).max()
    else:
        m = 0.5 * (np.abs(RHO[s, "a"][np.ix_(win, win)]) + np.abs(RHO[s, "b"][np.ix_(win, win)])); m = m / m.max()
    mats.append((s, c0, m))
vmax = 1.0
for k, (s, c0, m) in enumerate(mats):
    ax = fig.add_subplot(sub[0, k])
    ext = [c0 - HALF - 0.5, c0 + HALF + 0.5] * 2 if D_WIN == "dominant" else [dax[0] - 0.5, dax[-1] + 0.5] * 2
    if D_MODE == "complex":
        from scatterem.vis.complex_color import complex_to_rgba
        ax.imshow(complex_to_rgba(np.abs(m) ** 0.7, np.angle(m)), origin="lower", interpolation="nearest", extent=ext)
    else:
        im = ax.imshow(m, cmap=cm, vmin=0, vmax=vmax, origin="lower", interpolation="nearest", extent=ext)
    if D_WIN != "dominant":
        ax.set_xticks(DTICKS); ax.set_yticks(DTICKS)
        xl = [f"{t:.0f}".replace("-", "\u2212") for t in DTICKS]           # edge labels only on the outer maps
        if k > 0:
            xl[0] = ""
        if k < len(mats) - 1:
            xl[-1] = ""
        ax.set_xticklabels(xl)
        if k > 0:
            ax.set_yticks([])
    lab = "device retracted" if ns.SCANS[s]["V"] is None else ("0 V" if ns.SCANS[s]["V"] == 0 else f"{ns.SCANS[s]['V']:+.1f} V")
    ax.text(0.04, 0.96, lab, transform=ax.transAxes, ha="left", va="top", color="w", fontsize=6)
    ax.set_xlabel(r"$l'$ ($\hbar$)")
    if k == 0:
        ax.set_ylabel(r"$l$ ($\hbar$)"); labels["d"] = ax
if D_MODE == "complex":
    # 2D legend: brightness = |rho| (same gamma as the maps), hue = arg rho
    from scatterem.vis.complex_color import complex_to_rgba
    amp_k, ph_k = np.meshgrid(np.linspace(0, 1, 64), np.linspace(-np.pi, np.pi, 128))
    cw = fig.add_subplot(sub[0, len(rep)]) if D_WIN != "dominant" else ax.inset_axes([1.10, 0.0, 0.32, 1.0])
    cw.imshow(complex_to_rgba(amp_k ** 0.7, ph_k), origin="lower", aspect="auto", extent=[0, 1, -np.pi, np.pi])
    cw.yaxis.tick_right(); cw.yaxis.set_label_position("right")
    cw.set_yticks([-np.pi, 0, np.pi]); cw.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])        # font sizes as the other panels
    cw.set_xticks([0, 1]); cw.set_xticklabels(["0", "1"])
    for t, ha in zip(cw.get_xticklabels(), ("left", "right")):     # keep "0" clear of the last map's edge label
        t.set_ha(ha)
    cw.set_xlabel(r"$|\rho_{ll'}|$ (norm.)", labelpad=1); cw.set_ylabel(r"arg $\rho_{ll'}$", labelpad=0)
    if D_WIN != "dominant":                       # same height as the maps (square, so shorter than the column)
        ax.apply_aspect(); pm, pc = ax.get_position(), cw.get_position()
        cw.set_position([pc.x0, pm.y0, pc.width, pm.height])
else:
    cb = fig.colorbar(im, cax=ax.inset_axes([1.06, 0.0, 0.06, 1.0])); cb.set_label(r"$|\rho_{ll'}|$ (norm.)", labelpad=1)
    cb.ax.tick_params(labelsize=5)


for l_, ax in labels.items():
    if l_ == "d":                                  # top of the label level with the top of the maps
        ax.text(-0.3, 1.0, l_, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    else:
        ax.text(0.0, 1.03, l_, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")   # flush with the plot edge
if PREVIEW:
    fig.savefig(PREVIEW, dpi=300, bbox_inches="tight", pad_inches=0.02); raise SystemExit(0)
fig.savefig(os.path.join(FIG, f"fig_oam_sorter_native{SUF}.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(FIG, f"fig_oam_sorter_native{SUF}.pdf"), bbox_inches="tight", pad_inches=0.02)

if FIG_ONLY:
    raise SystemExit(0)

# ---- numbers
per_scan = {}
for s in scans:
    a, b = R[s, "a"], R[s, "b"]
    per_scan[str(s)] = dict(area=a["area"], V=a["V"], role=a["role"],
                            **{k: [a[k], b[k]] for k in ("mean_l", "width", "l_dom", "P_dom", "purity", "p0")},
                            mean_l_mean=both(s, "mean_l")[0], P_dom_mean=both(s, "P_dom")[0])
vort = [s for s in scans if ns.SCANS[s]["role"] == "vortex"]
summary = dict(
    P_dom_range_vortex=[min(both(s, "P_dom")[0] for s in vort), max(both(s, "P_dom")[0] for s in vort)] if vort else None,
    P_dom_range_all=[min(both(s, "P_dom")[0] for s in scans), max(both(s, "P_dom")[0] for s in scans)],
    max_diag_err=max(r["diag_err"] for r in R.values()))
alt_fits = {}
for ar in areas:
    sel = [s for s in scans if ns.SCANS[s]["area"] == ar and ns.SCANS[s]["role"] != "out"]
    x = np.array([ns.SCANS[s]["V"] for s in sel]); y = np.array([both(s, "mean_l_alt")[0] for s in sel])
    A = np.c_[x, np.ones_like(x)]; coef, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ coef
    se = np.sqrt((res ** 2).sum() / max(len(x) - 2, 1) * np.linalg.inv(A.T @ A).diagonal())
    alt_fits[str(ar)] = dict(gain=float(coef[0]), gain_err=float(se[0]), offset=float(coef[1]), offset_err=float(se[1]),
                             rms=float(np.sqrt((res ** 2).mean())), n=len(sel))
alt_name = "old_window_s2_rings_raw" if SORTER == "full" else "full_rings_gauge"
print("centre check ...", flush=True)
centre = oam_centre.centre_check([s for s in scans if ns.SCANS[s]["role"] != "vortex" or abs(ns.SCANS[s]["V"]) == 1.0])
json.dump(dict(method=dict(sorter="native_set.oam / oam_rho", rings=SORTER, sorter_kwargs=SKW, l_max=L_MAX, up=UP, axis="aperture intensity centroid",
                           ends="a, b; value = mean, spread = ends", fit="device-in states (0 V and vortices) per area"),
               scans=[int(s) for s in scans], fits={str(k): v for k, v in fits.items()}, summary=summary,
               per_scan=per_scan,
               alternative_sorter=dict(name=alt_name, fits=alt_fits,
                                       mean_l={str(s): [R[s, "a"]["mean_l_alt"], R[s, "b"]["mean_l_alt"]] for s in scans}),
               diagnostics_not_in_paper=dict(
                   note="g is not in the paper: it is dominated by the needle-shadow mask (shadow applied to the retracted "
                        "beam raises g from 0.06-0.10 to 0.55-0.67 with the old window) and by uncorrected aberrations",
                   g_definition="|rho_ij| / sqrt(rho_ii rho_jj), i dominant channel, j its more-populated neighbour",
                   g_per_scan={str(s): dict(g=[R[s, "a"]["g"], R[s, "b"]["g"]], l_nb=[R[s, "a"]["l_nb"], R[s, "b"]["l_nb"]])
                               for s in scans},
                   g_vortex_mean=float(np.mean([both(s, "g")[0] for s in vort])) if vort else None,
                   g_vortex_std=float(np.std([both(s, "g")[0] for s in vort])) if vort else None,
                   centre_sensitivity=centre)),
          open(os.path.join(FIG, f"oam_sorter_native_numbers{SUF}.json"), "w"), indent=1)
os.makedirs(DATA, exist_ok=True)
keys = ["scan", "end", "area", "V", "role", "purity", "p0", "mean_l", "width", "l_dom", "P_dom", "diag_err"]
with open(os.path.join(DATA, f"oam_sorter_native{SUF}.csv"), "w", newline="") as fh:
    wtr = csv.DictWriter(fh, fieldnames=keys); wtr.writeheader()
    for s in scans:
        for e in "ab":
            wtr.writerow({k: R[s, e][k] for k in keys})
with open(os.path.join(DATA, f"oam_sorter_native_spectra{SUF}.csv"), "w", newline="") as fh:
    wtr = csv.writer(fh); wtr.writerow(["l"] + [f"{s}{e}" for s in scans for e in "ab"])
    for i, l_ in enumerate(ls):
        wtr.writerow([int(l_)] + [f"{P[s, e][i]:.6e}" for s in scans for e in "ab"])
print(json.dumps(dict(fits=fits, summary=summary), indent=1))
