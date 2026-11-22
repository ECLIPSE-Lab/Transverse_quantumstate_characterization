"""Proposed Fig. 1: experiment sketch (a) and five delivered probe states (b-d), native detector (controls Z39, Z40).

a  the Blender sketch figures/fig1_setup/fig1_setup.png (fig1_setup_blender.py, textures of scan 1085 from
   fig1_setup_assets_native.py), with component labels
b  mode 0 in the aperture plane
c  modes 0-3 in real space (specimen plane)
   (pie: fractional power of the mode)
Rows: area 2 of the 15 Nov 2026 session, device retracted (1068), device in at 0 V (1087), +0.4 V (1082), +0.8 V (1085),
+1.0 V (1074); end a (one-mode start) of each reconstruction. Native 192 x 192 detector, 288 model grid, all 512 x 512
positions, probe masked in the needle shadow (except device retracted). Defocus and two-fold astigmatism are removed with
one common phase per probe (native_set.fit_quadratic); this changes no mode power. <l> is the mean of the two ends
from the corrected sorter, which also removes the astigmatism (figures/data/oam_sorter_native.csv).

Run:  NPZ=<folder with fast_<scan>_accurate_z39a.npz / z40a.npz> SWEEP_DIR=<2026-11-15_vortex> python fig1_combined.py
Writes typst/figures/fig1_combined.png / .pdf and fig1_combined_numbers.json.
"""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_probe_native import LAM, com, corrected, crop  # noqa: E402
from scatterem.vis.complex_color import complex_to_rgba, phase_wheel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "typst", "figures")
NPZ = os.environ["NPZ"]
ROWS = [(1068, "z40", "device retracted"), (1087, "z40", "0 V"), (1082, "z39", "+0.4 V"),
        (1085, "z39", "+0.8 V"), (1074, "z39", "+1.0 V")]
CR, CK = 128, 180              # crops (px of the 288 grid): real space 38 nm; aperture plane (aperture radius 74.5 px)
CR_ROW = {1068: 40, 1087: 80}  # smaller real-space crops (12 and 24 nm) for the compact device-retracted and 0 V probes
NSHOW, NPHYS = 4, 8
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.linewidth": 0.4, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "mathtext.fontset": "stixsans"})
MM = 1 / 25.4

data = []
for s, run, lab in ROWS:
    z = np.load(os.path.join(NPZ, f"fast_{s}_accurate_{run}a.npz"), allow_pickle=True)
    r = corrected(z); j = json.load(open(os.path.join(NPZ, f"fast_{s}_accurate_{run}a.json"))) \
        if os.path.exists(os.path.join(NPZ, f"fast_{s}_accurate_{run}a.json")) else {}
    r.update(scan=s, run=run, label=lab, purity=float((r["pw"] ** 2).sum()), l_mean=j.get("l_mean"))
    data.append(r)

# <l>: the corrected sorter with the astigmatism removed (fig_oam_sorter_native.py, native_set.oam), mean of the two ends
import csv  # noqa: E402
_lm = {}
for _r in csv.DictReader(open(os.path.join(FIG, "data", "oam_sorter_native.csv"))):
    _lm.setdefault(int(_r["scan"]), []).append(float(_r["mean_l"]))
lm = {k: float(np.mean(v)) for k, v in _lm.items()}
nums = json.load(open(os.path.join(FIG, "purity_z42_numbers.json")))
pm = {r["scan"]: r["purity_mean"] for r in nums["scans"]}; pm.update({r["scan"]: r["purity_mean"] for r in nums["refs"]})
for r in data:
    r["l_mean"] = lm[r["scan"]]
    r["purity_end_a"] = r["purity"]; r["purity"] = pm[r["scan"]]      # label: mean of the two ends, as in the text


def cplx(ax, w, gamma):
    amp = np.abs(w); amp = (amp / max(amp.max(), 1e-30)) ** gamma
    ax.imshow(complex_to_rgba(amp, np.angle(w)), interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def pie(host, frac, color):
    """Pie in the top-left corner of a panel: wedge of 360 frac degrees (this mode's power) and the percentage."""
    pos = host.get_position(); d = 0.2 * pos.width
    pax = fig.add_axes([pos.x0 + 0.03 * pos.width, pos.y1 - 0.03 * pos.height - d * W / H, d, d * W / H])
    pax.set_xlim(-1, 1); pax.set_ylim(-1, 1); pax.set_aspect("equal"); pax.axis("off")
    pax.add_patch(Wedge((0, 0), 1, -270, 90, facecolor="#20202a", edgecolor="none"))
    pax.add_patch(Wedge((0, 0), 1, 90 - 360 * float(frac), 90, facecolor=color, edgecolor="none"))
    pax.add_patch(Wedge((0, 0), 1, 0, 360, facecolor="none", edgecolor="white", lw=0.3))
    fig.text(pos.x0 + 0.03 * pos.width + d * 1.12, pos.y1 - 0.03 * pos.height - d * W / H / 2, f"{100 * frac:.0f}%",
             ha="left", va="center", color="white", fontsize=5, fontweight="bold")


def letter(x, y, t):
    fig.text(x * MM / W, 1 - y * MM / H, t, fontsize=8, fontweight="bold", va="top", ha="left")


# ---------------------------------------------------------------- layout (mm)
W, H = 183 * MM, 110 * MM
fig = plt.figure(figsize=(W, H))


def axmm(x, y, w, h):          # x, y from the top-left corner, in mm
    return fig.add_axes([x * MM / W, 1 - (y + h) * MM / H, w * MM / W, h * MM / H])


# a: sketch
img = plt.imread(os.path.join(FIG, "fig1_setup", "fig1_setup.png"))
# crop the white border of the render (keep the left side for the labels)
dark = (img[..., :3].min(-1) < 0.96).astype(bool)
rows, cols = np.where(dark.any(1))[0], np.where(dark.any(0))[0]
Y0, Y1, X1 = max(0, rows[0] - 25), min(img.shape[0], rows[-1] + 25), min(img.shape[1], cols[-1] + 25)
img = img[Y0:Y1, :X1]
ih, iw = img.shape[:2]; ah = 107.0; aw = ah * iw / ih
a = axmm(0.0, 2.5, aw, ah); a.imshow(img, interpolation="lanczos"); a.axis("off")
# component labels: leader lines end at the leftmost point of each component (fig1_setup_anchors.json, written
# by fig1_setup_blender.py), text 120 px above it at the left margin
anc = json.load(open(os.path.join(FIG, "fig1_setup", "fig1_setup_anchors.json")))["leftmost_px"]
LABELS = [("electron source", "source"), ("C2 aperture", "c2"), ("MEMS phase plate\n(C3 aperture plane)", "mems"),
          ("specimen $O(\\mathbf{r})$,\ndefines the measurement\noperators $\\Pi_{\\mathbf{k},\\mathbf{R}}$", "specimen"), ("detector", "detector")]
LABELS = [(t, (30, anc[k][1] - Y0 - (165 if "\n" in t else 120)), (anc[k][0] + 12, anc[k][1] - Y0)) for t, k in LABELS]
for t, xyt, xy in LABELS:
    a.annotate(t, xy=xy, xytext=xyt, textcoords="data", fontsize=6, ha="left", va="bottom", color="0.15",
               linespacing=1.05, math_fontfamily="dejavusans", arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35", shrinkA=0.5, shrinkB=0,
                                                 connectionstyle="angle,angleA=0,angleB=90,rad=0"))
# the first field slice below the device: the delivered state (leftmost saturated pixel of the slice in the render)
a.annotate("free electron with\ntransverse quantum state $\\rho$", xy=(936 + 12, 1585 - Y0),
           xytext=(30, 1585 - Y0), textcoords="data", fontsize=6, ha="left", va="center", color="0.15",
           linespacing=1.05, math_fontfamily="dejavusans", arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35", shrinkA=0.5, shrinkB=0,
                                             connectionstyle="angle,angleA=0,angleB=90,rad=0"))
letter(0.5, 1.0, "a")

# b, c: probe rows
x0 = aw + 2.0                  # start of the right block
top, rh, P, g = 7.5, 20.3, 19.0, 0.7          # first row top, row pitch, panel size, gap between modes
xl = x0                        # labels
xb = x0 + 16.0                 # b
xc = xb + P + 2.5              # c
letter(xb - 2.6, 1.0, "b"); letter(xc - 2.6, 1.0, "c")
fig.text((xb + P / 2) * MM / W, 1 - 5.6 * MM / H, "aperture plane", ha="center", fontsize=6)
for m in range(NSHOW):
    fig.text((xc + m * (P + g) + P / 2) * MM / W, 1 - 5.6 * MM / H, f"mode {m}", ha="center", fontsize=6)

MODE_COLORS = ["#f2c14e", "#ef8354", "#4d9078", "#6c5ce7"]   # pie colour per mode, as in the earlier gallery
for i, r in enumerate(data):
    y = top + i * rh
    dpx = 1.0 / (r["n"] * r["dk"])                       # real-space pixel (Angstrom)
    lab = r["label"]
    fig.text(xl * MM / W, 1 - (y + 1.5) * MM / H, lab.replace("device ", "device\n"), fontsize=6.5, fontweight="bold",
             va="top", linespacing=1.0)
    lstr = (r"$\langle l\rangle$ = " + (f"{r['l_mean']:+.1f}".replace("-", "−") if abs(r["l_mean"]) > 0.05 else "0") + " ħ")
    fig.text(xl * MM / W, 1 - (y + (9.0 if "device" in lab else 6.5)) * MM / H, lstr, fontsize=6, va="top")
    fig.text(xl * MM / W, 1 - (y + (12.0 if "device" in lab else 9.5)) * MM / H,
             r"Tr $\rho^2$ = " + f"{r['purity']:.2f}", fontsize=6, va="top")
    ab = axmm(xb, y, P, P); cplx(ab, crop(r["Ac"][0], CK), 0.9)
    cen = com(r["Qc"][:NSHOW], r["pw"])
    cr = CR_ROW.get(r["scan"], CR)
    for m in range(NSHOW):
        ac = axmm(xc + m * (P + g), y, P, P); cplx(ac, crop(r["Qc"][m], cr, cen), 0.75)
        pie(ac, r["pw"][m], MODE_COLORS[m])
        if m == 0:
            ac_mode0 = ac
        if i == 0 and m == NSHOW - 1:
            wheel_host = ac
    if i == 0:   # aperture-plane scale bar, lower left
        k1 = 1.0 / (r["dk"] * LAM * 1000)                 # 1 mrad in px
        ab.plot([10, 10 + k1], [CK - 11, CK - 11], color="white", lw=1.0, solid_capstyle="butt")
        ab.text(10 + k1 / 2, CK - 17, "1 mrad", color="white", fontsize=5, ha="center", va="bottom")
    # real-space scale bar on mode 0 of every row (the crops differ): about a quarter of the panel, 1/2/5/10 nm
    fov_nm = cr * dpx / 10.0
    bar_nm = min((1, 2, 5, 10), key=lambda b: abs(b - fov_nm / 4))
    nb, mg = bar_nm * 10.0 / dpx, cr / 16.0
    ac_mode0.plot([mg, mg + nb], [cr - mg, cr - mg], color="white", lw=1.0, solid_capstyle="butt")
    ac_mode0.text(mg + nb / 2, cr - mg - cr / 25.0, f"{bar_nm} nm", color="white", fontsize=5, ha="center", va="bottom")

# phase key: a hue ring inside the (almost empty) device-retracted mode-3 panel
host = wheel_host.get_position(); dw = 0.28 * host.width
ax_ = fig.add_axes([host.x1 - dw - 0.09 * host.width, host.y0 + 0.05 * host.height, dw, dw * W / H], projection="polar")
rgb, _ = phase_wheel()
T, R = np.meshgrid(np.linspace(-np.pi, np.pi, 257), np.linspace(0.62, 1.0, 2))
ax_.pcolormesh(T, R, T[:-1, :-1], cmap=matplotlib.colors.ListedColormap(rgb), shading="flat", vmin=-np.pi, vmax=np.pi)
ax_.set_ylim(0, 1); ax_.set_xticks([]); ax_.set_yticks([]); ax_.spines["polar"].set_visible(False); ax_.grid(False)
ax_.patch.set_alpha(0)
ax_.text(0, 0, "φ", ha="center", va="center", color="white", fontsize=5.5)
ax_.text(0.0, 1.32, "0", ha="center", va="center", color="white", fontsize=4.5)
ax_.text(np.pi, 1.36, "π", ha="center", va="center", color="white", fontsize=4.5)

out = os.path.join(FIG, "fig1_combined")
fig.savefig(out + ".png", dpi=600); fig.savefig(out + ".pdf")
json.dump([{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in
            dict(scan=r["scan"], run=r["run"], label=r["label"], purity=r["purity"], purity_end_a=r["purity_end_a"],
                 l_mean=r["l_mean"], powers=[float(p) for p in r["pw"]], **r["ab"]).items()} for r in data],
          open(out + "_numbers.json", "w"), indent=1)
print(out + ".png")
