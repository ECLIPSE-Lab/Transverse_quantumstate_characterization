"""Supplementary Movie 1: the OAM density matrix rho_ll' of every reconstructed state, both specimen areas.

Same display as main-text Fig. 4d: complex colouring (brightness = |rho_ll'| ** 0.7, scaled to the maximum of each state;
hue = arg rho_ll'), end a, common window |l|, |l'| <= 35. One frame per state: device retracted, then the voltages
from -1.0 to +1.0 V (0, +-0.4, +-0.6, +-0.8, +-1.0 V: the reconstructed scans). Areas 2 and 3 side by side.

Input: the sorter cache of fig_oam_sorter_native.py (~/scratch/mems_15nov/cache/oam_sorter_native{,_area3}.pkl;
run that script once per area first). Output: typst/figures/movie_rho_native.mp4 (H.264) and a frame strip
movie_rho_native_frames.png for checking.

Run:  python movie_rho_native.py           (needs ffmpeg)
"""
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from scatterem.vis.complex_color import complex_to_rgba  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "typst", "figures")
CACHE = os.environ.get("CACHE_DIR", os.path.expanduser("~/scratch/mems_15nov/cache"))
LW, GAMMA, FPS, HOLD = 35, 0.7, 10, 10            # window, brightness gamma, frames per second, frames per state
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def load(suf):
    R, _, RHO, ls = pickle.load(open(os.path.join(CACHE, f"oam_sorter_native{suf}.pkl"), "rb"))
    states = {}
    for (s, e), r in R.items():
        if e == "a":
            states[r["V"]] = dict(scan=s, rho=RHO[s, "a"],
                                  l=0.5 * (R[s, "a"]["mean_l"] + R[s, "b"]["mean_l"]))
    return states, np.asarray(ls)


A = {2: load(""), 3: load("_area3")}
order = [None] + sorted(v for v in A[2][0] if v is not None)          # device retracted, then by voltage
ls = A[2][1]; sel = np.flatnonzero(np.abs(ls) <= LW); ext = (-LW - 0.5, LW + 0.5, -LW - 0.5, LW + 0.5)
ticks = [-LW, -20, 0, 20, LW]


def rgba(st):
    m = st["rho"][np.ix_(sel, sel)]; m = m / np.abs(m).max()
    return complex_to_rgba(np.abs(m) ** GAMMA, np.angle(m))


fig = plt.figure(figsize=(7.2, 3.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.16], wspace=0.12, left=0.08, right=0.93, top=0.84, bottom=0.14)
ax = [fig.add_subplot(gs[0, i]) for i in range(2)]
ims, txt = [], []
for i, area in enumerate((2, 3)):
    ims.append(ax[i].imshow(rgba(A[area][0][order[0]]), origin="lower", interpolation="nearest", extent=ext))
    ax[i].set_xticks(ticks); ax[i].set_yticks(ticks); ax[i].set_xlabel(r"$l'$ ($\hbar$)")
    ax[i].set_title(f"specimen area {area}", fontsize=8)
    txt.append(ax[i].text(0.04, 0.96, "", transform=ax[i].transAxes, color="w", ha="left", va="top", fontsize=8))
ax[0].set_ylabel(r"$l$ ($\hbar$)"); ax[1].set_yticklabels([])
cw = fig.add_subplot(gs[0, 2])                                          # 2D legend: brightness = |rho|, hue = arg rho
ak, pk = np.meshgrid(np.linspace(0, 1, 64), np.linspace(-np.pi, np.pi, 128))
cw.imshow(complex_to_rgba(ak ** GAMMA, pk), origin="lower", aspect="auto", extent=(0, 1, -np.pi, np.pi))
cw.yaxis.tick_right(); cw.yaxis.set_label_position("right")
cw.set_yticks([-np.pi, 0, np.pi]); cw.set_yticklabels([r"$-\pi$", "0", r"$\pi$"]); cw.set_xticks([0, 1])
cw.set_xlabel(r"$|\rho_{ll'}|$ (norm.)"); cw.set_ylabel(r"arg $\rho_{ll'}$")
cw.apply_aspect(); ax[0].apply_aspect(); p0, pc = ax[0].get_position(), cw.get_position()
cw.set_position((pc.x0, p0.y0, pc.width, p0.height))
head = fig.text(0.5, 0.95, "", ha="center", va="center", fontsize=11, fontweight="bold")


def show(v):
    head.set_text("device retracted" if v is None else ("0 V" if v == 0 else f"{v:+.1f} V".replace("-", "\u2212")))
    for i, area in enumerate((2, 3)):
        st = A[area][0][v]
        ims[i].set_data(rgba(st))
        txt[i].set_text(r"$\langle l\rangle$ = " + (f"{st['l']:+.1f}".replace("-", "−") if abs(st["l"]) > 0.05 else "0")
                        + r" $\hbar$")


out = os.path.join(FIG, "movie_rho_native.mp4")
w = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"], metadata=dict(title="rho_ll' of all states"))
with w.saving(fig, out, dpi=200):
    for v in order:
        show(v)
        for _ in range(HOLD):
            w.grab_frame()
print(out)

# frame strip for checking (area 2 only)
fs, axs = plt.subplots(1, len(order), figsize=(1.2 * len(order), 1.4))
for a_, v in zip(axs, order):
    a_.imshow(rgba(A[2][0][v]), origin="lower", interpolation="nearest", extent=ext); a_.set_xticks([]); a_.set_yticks([])
    a_.set_title("retr." if v is None else f"{v:+.1f}", fontsize=6)
fs.savefig(os.path.join(HERE, "..", "typst", "figures", "movie_rho_native_frames.png"), dpi=200, bbox_inches="tight")
