"""Reconstructed specimen phase of the native-sampling reconstructions (controls Z39, Z40, Z41), for one specimen area.

Input: native_set.load(scan, "a") for every scan of area AREA that available("a") returns (end a, one-mode start). New
scans in the
NPZ folder (for example the negative voltages of Z41) appear without code changes.

The stored object is the complex potential V of the transmission exp(i V) (scatterem, NZ = 1), so the specimen phase
is Re V (no phase wrap) and the amplitude is exp(-Im V). The object shares the real-space pixel of the 288 probe grid,
dx = 1 / (288 dk) = 2.97 A (dk per scan; it differs by < 0.2 % between scans); the scan step is dr = 3.717 A.
Processing, for display and for the FRC:
  1. de-rotate by the scan rotation (calib "rotation", 3.0 deg). The runs keep the object in the lab frame
     (paper_stage2.build_model: object_in_scan_frame=False), so the 512 x 512 raster covers a turned square;
     scipy.ndimage.rotate by +rotation makes its edges axis-aligned (checked: edge sharpness of Re V and Im V peaks
     at +3.0 deg),
  2. register each scan to the 0 V scan of its area, else to its first device-in scan (phase correlation, 1/10 px;
     the device-in scans sit within 0.2 px, the device-retracted scans are displaced by 6-15 nm),
  3. crop the central CROP x CROP px (560 px, 167 nm): the 512 x 512 probe centres span 512 dr / dx = 640 px; the
     crop drops the low-coverage border of the 960 px canvas plus 40 px per margin, because the device-retracted
     reconstructions are valid only to about the scan edge and are moved by up to 34 px in step 2,
  4. subtract a least-squares quadratic surface (1, x, y, x^2, y^2, xy) fitted on the crop.
All panels share one display range (2-98 % of the crops of the area). Object consistency: mean pairwise Fourier-ring
correlation (FRC) between the processed reconstructions of one area (Tukey window, 10 % taper, against the edge
of the crop); the half-period where the mean FRC first drops below 0.5 is reported, for all scans of the area and for
the device-in scans only.

Layout: one row up to 6 scans, else 2 rows (10 scans with the negative voltages: 2 x 5).
Outputs (FIG_DIR, default ../typst/figures), 300 dpi PNG and PDF:
  AREA=2 (default, main text): fig_objects_native.png/.pdf, objects_native_numbers.json
  AREA=3 (SI):                 fig_objects_native_area3.png/.pdf, objects_native_numbers_area3.json
Run:  CUDA_VISIBLE_DEVICES="" AREA=2 python fig_objects_native.py          (env: AREA, NPZ, FIG_DIR)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import rotate, shift
from scipy.signal.windows import tukey
from skimage.registration import phase_cross_correlation

import native_set as ns
from common import FIG_DIR, savefig

END = "a"
AREA = int(os.environ.get("AREA", "2"))
SUFFIX = "" if AREA == 2 else f"_area{AREA}"
CROP = 560                         # px: 640 px span of the probe centres (512 dr / dx) less 40 px per margin
SCALE_NM = 50.0
FRC_TAPER = 0.1


def prepare(d):
    """Re V de-rotated into the scan frame (full canvas), and the pixel size (A)."""
    return rotate(d["obj"].real.astype(float), d["calib"]["rotation"], reshape=False, order=1, mode="nearest"), \
        1.0 / (d["Q"].shape[-1] * d["dk"])


def crop(a, dy=0.0, dx=0.0):
    if dy or dx:
        a = shift(a, (dy, dx), order=1, mode="nearest")
    c0, c1 = a.shape[0] // 2 - CROP // 2, a.shape[1] // 2 - CROP // 2
    return a[c0:c0 + CROP, c1:c1 + CROP]


def detrend(p):
    y, x = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    x, y = (x / p.shape[1] - 0.5).ravel(), (y / p.shape[0] - 0.5).ravel()
    A = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)
    coef, *_ = np.linalg.lstsq(A, p.ravel(), rcond=None)
    return p - (A @ coef).reshape(p.shape)


def frc_halfperiod(objs, dx_a):
    """Mean pairwise FRC; half-period (nm) where it first drops below 0.5, and the curve (q in 1/nm, FRC)."""
    w = np.outer(tukey(CROP, FRC_TAPER), tukey(CROP, FRC_TAPER))
    F = [np.fft.fftshift(np.fft.fft2((o - o.mean()) * w)) for o in objs]
    yy, xx = np.mgrid[0:CROP, 0:CROP]
    r = np.round(np.hypot(yy - CROP // 2, xx - CROP // 2)).astype(int).ravel()
    curves = []
    for i in range(len(F)):
        for j in range(i + 1, len(F)):
            A, B = F[i].ravel(), F[j].ravel()
            num = np.bincount(r, (A * B.conj()).real)
            curves.append(num / np.sqrt(np.bincount(r, abs(A) ** 2) * np.bincount(r, abs(B) ** 2) + 1e-30))
    frc = np.mean(curves, 0)[:CROP // 2]
    below = np.where(frc[1:] < 0.5)[0]
    r05 = below[0] + 1 if len(below) else CROP // 2
    q = np.arange(CROP // 2) / (CROP * dx_a / 10)              # 1/nm
    return 1.0 / (2 * q[r05]), q, frc


def label(d):
    return "device\nretracted" if d["role"] == "out" else ("0 V" if d["V"] == 0 else f"{d['V']:+.1f} V")


def add_scalebar(ax, length_px, text):
    n = CROP; x0, y1, h = 0.06 * n, 0.94 * n, 0.025 * n
    ax.add_patch(Rectangle((x0, y1 - h), length_px, h, facecolor="white", edgecolor="black", lw=0.4, zorder=5))
    ax.text(x0, y1 - h - 0.02 * n, text, ha="left", va="bottom", color="white", fontsize=8, fontweight="bold",
            zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))


def main():
    scans = [s for s in ns.available(END) if ns.SCANS[s]["area"] == AREA]
    areas = sorted({ns.SCANS[s]["area"] for s in scans})
    D, P = {}, {}
    for s in scans:
        d = ns.load(s, END); P[s], d["dx"] = prepare(d); D[s] = d
    dx_a = float(np.mean([D[s]["dx"] for s in scans]))
    out = dict(area=AREA, end=END, crop_px=CROP, crop_nm=CROP * dx_a / 10, dx_A=dx_a,
               dx_A_range=[min(D[s]["dx"] for s in scans), max(D[s]["dx"] for s in scans)],
               dr_A=D[scans[0]]["dr"], derotation_deg=sorted({D[s]["calib"]["rotation"] for s in scans}),
               detrend="least-squares 1, x, y, x^2, y^2, xy on the crop", frc_window=f"Tukey {FRC_TAPER}",
               areas={})
    obj, groups = {}, {}
    for a in areas:
        ss = [s for s in scans if ns.SCANS[s]["area"] == a]
        ref = next((s for s in ss if D[s]["role"] == "zero"), next((s for s in ss if D[s]["role"] != "out"), ss[0]))
        r0 = crop(P[ref])
        for s in ss:
            sh = (0.0, 0.0) if s == ref else phase_cross_correlation(r0 - r0.mean(), crop(P[s]) - crop(P[s]).mean(),
                                                                     upsample_factor=10)[0]
            obj[s] = detrend(crop(P[s], *sh)); D[s]["shift_px"] = [float(v) for v in sh]
        groups[a] = ss
        hp_all, _, _ = frc_halfperiod([obj[s] for s in ss], dx_a)
        din = [s for s in ss if D[s]["role"] != "out"]
        hp_in, q, frc = frc_halfperiod([obj[s] for s in din], dx_a)
        out["areas"][str(a)] = dict(
            scans=[dict(scan=s, V=D[s]["V"], role=D[s]["role"], shift_px=D[s]["shift_px"],
                        shift_nm=float(np.hypot(*D[s]["shift_px"]) * dx_a / 10)) for s in ss],
            reference=ref, frc05_halfperiod_nm_all=float(hp_all), frc05_halfperiod_nm_device_in=float(hp_in),
            n_pairs_all=len(ss) * (len(ss) - 1) // 2, n_pairs_device_in=len(din) * (len(din) - 1) // 2)
        print(f"area {a}: {len(ss)} scans, ref {ref}; FRC 0.5 half-period {hp_all:.1f} nm (all), "
              f"{hp_in:.1f} nm (device in, {len(din)} scans)")
    m = CROP // 8
    vlo, vhi = np.percentile(np.stack([obj[s][m:-m, m:-m] for s in scans]), [2, 98])
    out["display_range_rad"] = [float(vlo), float(vhi)]
    print(f"display range [{vlo:.3f}, {vhi:.3f}] rad, dx {dx_a:.3f} A, crop {CROP * dx_a / 10:.0f} nm")

    nmax = max(len(g) for g in groups.values())
    ncol = nmax if nmax <= 6 else int(np.ceil(nmax / 2))
    rows = {a: int(np.ceil(len(g) / ncol)) for a, g in groups.items()}
    w, g, gb, lm = 1.15, 0.03, 0.08, 0.22          # panel, gap, extra gap between areas, left margin (inch)
    cb_gap, cb_w, rm = 0.07, 0.07, 0.42             # colour bar: gap, width, right margin for its labels (inch)
    W = lm + ncol * w + (ncol - 1) * g + cb_gap + cb_w + rm
    H = sum(rows.values()) * (w + g) + (len(groups) - 1) * gb - g
    fig = plt.figure(figsize=(W, H)); y = H
    for a, ss in groups.items():
        for k, s in enumerate(ss):
            r, c = divmod(k, ncol)
            ax = fig.add_axes([(lm + c * (w + g)) / W, (y - (r + 1) * w - r * g) / H, w / W, w / H])
            ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(obj[s], cmap="gray", vmin=vlo, vmax=vhi, extent=(0, CROP, CROP, 0))
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_edgecolor("0.5")
            ax.text(0.04, 0.96, label(D[s]), transform=ax.transAxes, ha="left", va="top", color="white", fontsize=7,
                    fontweight="bold", linespacing=1.0,
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
            if c == 0:
                ax.set_ylabel(f"area {a}" if r == 0 else "", fontsize=9, labelpad=3)
            if a == areas[0] and k == 0:
                add_scalebar(ax, SCALE_NM * 10 / dx_a, f"{SCALE_NM:.0f} nm")
        y -= rows[a] * (w + g) + gb
    # colour bar of the common display range, full figure height (reviewer R2.4)
    x_cb = lm + ncol * w + (ncol - 1) * g + cb_gap
    cax = fig.add_axes([x_cb / W, 0.0, cb_w / W, 1.0])
    sm = plt.cm.ScalarMappable(cmap="gray", norm=plt.Normalize(vlo, vhi))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("phase (rad)", fontsize=8, labelpad=2); cb.ax.tick_params(labelsize=7, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    savefig(fig, f"fig_objects_native{SUFFIX}.png", dpi=300, pdf=True, pad_inches=0.01)
    with open(os.path.join(FIG_DIR, f"objects_native_numbers{SUFFIX}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(FIG_DIR, f"objects_native_numbers{SUFFIX}.json"))


if __name__ == "__main__":
    main()
