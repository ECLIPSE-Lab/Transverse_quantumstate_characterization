"""Probe modes of the native-detector reconstructions (controls Z38, Z39, Z40), with defocus and astigmatism removed.

Native runs: 192 x 192 detector pixels (no binning), model far field on a 288 grid, all 512 x 512 positions, two ends
(a: one-mode start, b: direct nine-mode start). Z38: probe not masked in the needle shadow; Z39: masked (CHOP_MASK=1),
8 scans at positive voltage; Z40: masked, 0 V (1087, 1118) and device retracted (1068, 1096, no mask).

Aberration removal (display only). The 8 physical modes are orthogonalised (eigenmodes of the mode stack, sorted by
power). In the aperture plane A_m(k) = F[P_m], one common phase
    chi(k) = c1 |k|^2 + a (kx^2 - ky^2) + 2 b kx ky + tx kx + ty ky        (k in pixels about the aperture centroid)
is fitted by weighted least squares to the phase differences of neighbouring pixels, angle(A(k + e) conj A(k)), of all
modes (weight |A(k + e)| |A(k)|, pixels with amplitude > 5 % of the maximum, radius > 10 px to avoid the vortex core).
The fit is repeated on the corrected modes until it converges, so phase wraps of the first pass do not bias it. The
azimuthal vortex phase is orthogonal to these terms for a round aperture. exp(-i (c1, a, b terms)) is applied to every
mode; the tilt is fitted but not removed (it only shifts the probe). A coherent aberration is common to all modes, so
this changes neither the mode powers nor the purity. Defocus and astigmatism in length units:
    df = c1 / (pi lambda dk^2),  A1 = sqrt(a^2 + b^2) / (pi lambda dk^2)   (sign: chi = pi lambda df |q|^2).

Outputs (FIG_OUT, default figures/probes_native):
  probes_<run>.png        every scan and end of the run: modes 0-3 in the aperture plane and in real space
  probes_check.png        mode 0 and the total intensity before and after the correction, end a, Z39 and Z40
  probes_gallery_candidate.png   candidate for the paper gallery: Z39/Z40 end a, per area from device out to +1.0 V
  probes_aberrations.csv  fitted df, A1, angle, iterations per run, scan and end
  fig_probe_gallery_native_area<2|3>.png/.pdf (GALLERY_OUT, default typst/figures): Supplementary Figs. S1 and S2,
                          every scan of one area (Z39 / Z40 / Z41, end a), device out, 0 V, then by voltage

Run:  NPZ=<folder with fast_<scan>_accurate_<run><end>.npz> SWEEP_DIR=<2026-11-15_vortex> python fig_probe_native.py
"""
import csv
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar  # noqa: E402
from scatterem.vis.complex_color import add_phase_colorbar, complex_to_rgba  # noqa: E402

from native_set import fit_quadratic  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.environ.get("NPZ", "")
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "..", "typst", "figures", "probes_native"))
GOUT = os.environ.get("GALLERY_OUT", os.path.join(HERE, "..", "typst", "figures"))
SW = os.environ.get("SWEEP_DIR", "")
LAM = 0.025079                     # Angstrom, 200 kV
NM = 4                             # modes shown
CR, CK = 80, 150                  # crops: real space and aperture plane (px of the 288 grid)
volt = {}
for blk, d in ((1, "E_sweeps"), (2, "E_sweeps_block2")) if SW else ():
    for r in csv.DictReader(open(os.path.join(SW, d, "sweep_log.csv"))):
        volt[int(r["scan"])] = (2 if blk == 1 else 3, float(r["V"]))
volt.update({1068: (2, None), 1096: (3, None)})          # device retracted
volt.setdefault(1087, (2, 0.0)); volt.setdefault(1118, (3, 0.0))


def physical(z):
    P = z["probe"][:, 0]; n = len(z["mode_powers"])
    F = P[:n].reshape(n, -1).astype(np.complex128)
    lam, U = np.linalg.eigh(F @ F.conj().T); lam, U = lam[::-1], U[:, ::-1]
    return (U.conj().T @ F).reshape(n, *P.shape[-2:]), lam / lam.sum()


def ap(Q):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(Q, axes=(-2, -1))), axes=(-2, -1))


def real(A):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(A, axes=(-2, -1))), axes=(-2, -1))


def corrected(z):
    Q, pw = physical(z); A = ap(Q)
    coef, (x, y), it = fit_quadratic(A, pw)
    chi2 = coef[0] * (x ** 2 + y ** 2) + coef[1] * (x ** 2 - y ** 2) + 2 * coef[2] * x * y
    Ac = A * np.exp(-1j * chi2)
    c = json.loads(str(z["calib"])); dk = c["dk"]; s = np.pi * LAM * dk ** 2
    ab = dict(df_nm=coef[0] / s / 10, A1_nm=np.hypot(coef[1], coef[2]) / s / 10,
              A1_deg=np.degrees(0.5 * np.arctan2(coef[2], coef[1])), iters=it)
    return dict(Q=Q, A=A, Qc=real(Ac), Ac=Ac, pw=pw, ab=ab, dk=dk, n=A.shape[-1])


def crop(a, c, cen=None):
    n = a.shape[-1]
    cy, cx = (n // 2, n // 2) if cen is None else cen
    return a[..., cy - c // 2:cy + c // 2, cx - c // 2:cx + c // 2]


def com(Q, pw):
    I = (np.abs(Q) ** 2 * pw[:len(Q), None, None]).sum(0); n = I.shape[-1]
    yy, xx = np.mgrid[:n, :n]
    return int(round((yy * I).sum() / I.sum())), int(round((xx * I).sum() / I.sum()))


def cplx(ax, w, gamma=1.0):
    amp = np.abs(w); amp = (amp / max(amp.max(), 1e-30)) ** gamma
    ax.imshow(complex_to_rgba(amp, np.angle(w)), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])


def bar(ax, px, label):
    ax.add_artist(AnchoredSizeBar(ax.transData, px, label, "lower right", pad=0.2, color="white", frameon=False,
                                  size_vertical=max(1, px / 25), fontproperties={"size": 4}))


def label(s, end=None):
    area, V = volt.get(s, (None, None))
    v = "device out" if V is None else f"{V:+.1f} V"
    return f"{s} (area {area}, {v})" + (f", end {end}" if end else "")


def load(run, s, e):
    f = os.path.join(NPZ, f"fast_{s}_accurate_{run}{e}.npz")
    return np.load(f, allow_pickle=True) if os.path.exists(f) else None


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cache, table = {}, []
    for f in sorted(glob.glob(os.path.join(NPZ, "fast_*_accurate_z*[ab].npz"))):
        b = os.path.basename(f)[:-4].split("_"); s, tag = int(b[1]), b[3]; run, e = tag[:-1], tag[-1]
        z = np.load(f, allow_pickle=True); r = corrected(z); jl = json.loads(str(z["meta"])) if "meta" in z else {}
        cache[(run, s, e)] = r
        table.append(dict(run=run, scan=s, end=e, purity=float((r["pw"] ** 2).sum()), **{k: round(float(v), 2) for k, v in r["ab"].items()}))
        print(table[-1], flush=True)
    with open(os.path.join(OUT, "probes_aberrations.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); [w.writerow(t) for t in table]


    def scan_order(s):
        area, V = volt.get(s, (9, None))
        return (area, -99 if V is None else V)


    def overview(run):
        keys = sorted({(s, e) for (r, s, e) in cache if r == run}, key=lambda t: (scan_order(t[0]), t[1]))
        nr = len(keys)
        fig = plt.figure(figsize=(2 * NM * 0.9 + 1.6, nr * 0.95 + 0.6))
        gs = fig.add_gridspec(nr, 2 * NM + 2, width_ratios=[1] * NM + [0.15] + [1] * NM + [0.12], hspace=0.08, wspace=0.04)
        for i, (s, e) in enumerate(keys):
            r = cache[(run, s, e)]; cen = com(r["Qc"][:NM], r["pw"])
            dpx = 1.0 / (r["n"] * r["dk"])
            for j in range(NM):
                a1 = fig.add_subplot(gs[i, j]); cplx(a1, crop(r["Ac"][j], CK), 0.9)
                a1.text(3, 12, f"{j}: {100 * r['pw'][j]:.0f}%", color="white", fontsize=4.5)
                a2 = fig.add_subplot(gs[i, NM + 1 + j]); cplx(a2, crop(r["Qc"][j], CR, cen), 0.8)
                if j == 0:
                    a1.set_ylabel(f"{s} {e}\n" + label(s).split("(")[1].rstrip(")") +
                                  f"\nTr$\\rho^2$ {float((r['pw'] ** 2).sum()):.3f}", fontsize=4.5)
                    if i == 0:
                        bar(a1, 1.0 / (r["dk"] * LAM * 1000), "1 mrad"); bar(a2, 100 / dpx, "10 nm")
                if i == 0:
                    a1.set_title(f"aperture plane, mode {j}", fontsize=5); a2.set_title(f"real space, mode {j}", fontsize=5)
        cax = fig.add_subplot(gs[nr // 2 - 1:nr // 2 + 1, -1]); add_phase_colorbar(fig, cax); cax.set_title("phase", fontsize=5)
        fig.suptitle(f"{run}: probe modes 0-3, defocus and astigmatism removed (one common phase per scan and end); "
                     f"lightness = amplitude (each panel scaled to its maximum), hue = phase", fontsize=6, y=1 - 0.15 / (nr * 0.95 + 0.6))
        f = os.path.join(OUT, f"probes_{run}.png"); fig.savefig(f, dpi=220, bbox_inches="tight"); plt.close(fig); print(f)


    for run in sorted({k[0] for k in cache}):
        overview(run)

    # check: before / after, mode 0 and total intensity, end a of Z39 and Z40
    keys = sorted([(r, s) for (r, s, e) in cache if r in ("z39", "z40") and e == "a"], key=lambda t: scan_order(t[1]))
    fig, ax = plt.subplots(4, len(keys), figsize=(len(keys) * 0.95, 4.2))
    for j, (run, s) in enumerate(keys):
        r = cache[(run, s, "a")]; cen0 = com(r["Q"][:NM], r["pw"]); cen1 = com(r["Qc"][:NM], r["pw"])
        cplx(ax[0, j], crop(r["A"][0], CK), 0.9); cplx(ax[1, j], crop(r["Ac"][0], CK), 0.9)
        for k, (Q, cen) in enumerate(((r["Q"], cen0), (r["Qc"], cen1))):
            I = crop((np.abs(Q[:8]) ** 2 * r["pw"][:, None, None]).sum(0), CR, cen)
            ax[2 + k, j].imshow(I, cmap="inferno"); ax[2 + k, j].set_xticks([]); ax[2 + k, j].set_yticks([])
        ab = r["ab"]
        ax[0, j].set_title(f"{s} {run}\n" + label(s).split("(")[1].rstrip(")") + f"\ndf {ab['df_nm']:.0f} nm\nA1 {ab['A1_nm']:.0f} nm",
                           fontsize=4.5)
    for i, t in enumerate(("mode 0, aperture,\nas reconstructed", "mode 0, aperture,\ncorrected",
                           "total intensity,\nas reconstructed", "total intensity,\ncorrected")):
        ax[i, 0].set_ylabel(t, fontsize=5)
    fig.tight_layout(pad=0.3); f = os.path.join(OUT, "probes_check.png"); fig.savefig(f, dpi=220); plt.close(fig); print(f)

    # candidate gallery: area rows, from device out to +1.0 V; per scan modes 0-3 aperture (top) and real (bottom), end a
    cols = {2: [1068, 1087, 1082, 1072, 1085, 1074], 3: [1096, 1118, 1106, 1110, 1107, 1105]}
    fig = plt.figure(figsize=(6 * (NM + 0.25) * 0.42, 4 * 0.42 + 0.75))
    gs = fig.add_gridspec(4, 6 * (NM + 1), hspace=0.04, wspace=0.03, height_ratios=[1, 1, 1, 1],
                          width_ratios=([1] * NM + [0.25]) * 6)
    for ia, area in enumerate((2, 3)):
        for ic, s in enumerate(cols[area]):
            run = "z40" if s in (1068, 1087, 1096, 1118) else "z39"
            r = cache.get((run, s, "a"))
            if r is None:
                continue
            cen = com(r["Qc"][:NM], r["pw"]); dpx = 1.0 / (r["n"] * r["dk"])
            for j in range(NM):
                a1 = fig.add_subplot(gs[2 * ia, ic * (NM + 1) + j]); cplx(a1, crop(r["Ac"][j], CK), 0.9)
                a2 = fig.add_subplot(gs[2 * ia + 1, ic * (NM + 1) + j]); cplx(a2, crop(r["Qc"][j], CR, cen), 0.8)
                a1.text(3, 14, f"{100 * r['pw'][j]:.0f}%", color="white", fontsize=4)
                if j == 0:
                    a1.set_title(label(s).split("(")[1].rstrip(")").replace("area ", "a") + f", {s}", fontsize=4.5, loc="left")
                    if ia == 0 and ic == 0:
                        bar(a1, 1.0 / (r["dk"] * LAM * 1000), "1 mrad"); bar(a2, 100 / dpx, "10 nm")
    f = os.path.join(OUT, "probes_gallery_candidate.png"); fig.savefig(f, dpi=300, bbox_inches="tight"); plt.close(fig); print(f)


    # SI galleries (Supplementary Figs. S1, S2): every scan of one area, end a of the production run, sorted device out,
    # 0 V, then by voltage. Labels: voltage, corrected-sorter <l> and purity of the shown end (oam_sorter_native*.csv).
    PROD = {"z39", "z40", "z41"}
    sorter = {}
    for suf in ("", "_area3"):
        for row in csv.DictReader(open(os.path.join(HERE, "..", "typst", "figures", "data", f"oam_sorter_native{suf}.csv"))):
            sorter[(int(row["scan"]), row["end"])] = (float(row["mean_l"]), float(row["purity"]))
    for area in (2, 3):
        scans = sorted({s for (r, s, e) in cache if r in PROD and e == "a" and volt.get(s, (9,))[0] == area},
                       key=lambda s: -99 if volt[s][1] is None else (-98 if s in (1087, 1118) else volt[s][1]))
        nr = len(scans); h = 0.78
        fig = plt.figure(figsize=(7.0, nr * h + 0.35))
        gs = fig.add_gridspec(nr, 2 * NM + 2, width_ratios=[1.25] + [1] * NM + [0.12] + [1] * NM,
                              hspace=0.05, wspace=0.03)
        for i, s in enumerate(scans):
            run = next(r for r in PROD if (r, s, "a") in cache); r = cache[(run, s, "a")]
            cen = com(r["Qc"][:NM], r["pw"]); dpx = 1.0 / (r["n"] * r["dk"])
            V = volt[s][1]; ml, pu = sorter[(s, "a")]
            vt = "device out" if V is None else f"{V:+.1f} V".replace("+0.0", "0.0").replace("-", "\u2212")
            al = fig.add_subplot(gs[i, 0]); al.axis("off")
            al.text(0.95, 0.5, f"{s}\n{vt}\n$\\langle l\\rangle$ {ml:+.1f}".replace("-", "\u2212") +
                    f" $\\hbar$\nTr$\\rho^2$ {pu:.3f}", ha="right", va="center", fontsize=6, transform=al.transAxes)
            for j in range(NM):
                a1 = fig.add_subplot(gs[i, 1 + j]); cplx(a1, crop(r["Ac"][j], CK), 0.9)
                a2 = fig.add_subplot(gs[i, NM + 2 + j]); cplx(a2, crop(r["Qc"][j], CR, cen), 0.8)
                for a in (a1, a2):
                    a.text(0.04, 0.96, f"{100 * r['pw'][j]:.0f}%", color="white", fontsize=5, va="top",
                           transform=a.transAxes)
                if i == 0:
                    a1.set_title(f"mode {j}", fontsize=6); a2.set_title(f"mode {j}", fontsize=6)
                    if j == 0:
                        bar(a1, 1.0 / (r["dk"] * LAM * 1000), "1 mrad"); bar(a2, 100 / dpx, "10 nm")
        top = [fig.axes[k] for k in range(len(fig.axes))][:1 + 2 * NM]   # row 0: label, then aperture/specimen pairs
        for name, axs in (("aperture plane", top[1::2]), ("specimen plane", top[2::2])):
            b0, b1 = axs[0].get_position(), axs[-1].get_position()
            fig.text(0.5 * (b0.x0 + b1.x1), b0.y1 + 0.022, name, ha="center", va="bottom", fontsize=7)
        for ext in ("png", "pdf"):
            f = os.path.join(GOUT, f"fig_probe_gallery_native_area{area}.{ext}")
            fig.savefig(f, dpi=300, bbox_inches="tight"); print(f)
        plt.close(fig)
