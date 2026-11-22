"""Movie --- fractional-Fourier propagation of the MEMS vortex probes.

For the dominant (mode-0) probe of every programmed charge l = +10 .. -10 we
sweep the *fractional* Fourier transform continuously through phase space:

    a = 0  aperture (reciprocal) plane
    a = 1  sample / real-space plane        (one ordinary Fourier transform)
    a = 2  detector / far-field plane       (two Fourier transforms)

Because the Fourier operator is 4-periodic (F^4 = identity), sweeping the order
a from 0 to 4 returns exactly to the start:

    aperture -> sample -> detector -> sample -> aperture

so the clip loops seamlessly with no reversal. The discrete fractional Fourier
transform uses the Hermite-Gauss eigenvectors of the DFT obtained from the
Dickinson--Steiglitz commuting matrix, so it is a genuine FrFT rather than an
ad-hoc interpolation. Each field is domain-colored (hue = phase, brightness =
amplitude), with per-panel brightness fixed across the loop so the energy is
seen to concentrate (sample) and spread (aperture/detector) rather than flicker.

3 s at 24 fps = 72 frames. Output: <FIG_DIR>/fig_frft_propagation.mp4.

Run:  python fig_frft_propagation.py            (env: DATA_DIR, FIG_DIR)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import hsv_to_rgb

from common import FIG_DIR, L_MAP, com_center, load_probe, to_fourier

FPS = 24
SECONDS = 3
NFRAMES = FPS * SECONDS                 # 72
GAMMA = 0.7                             # brightness gamma for domain coloring
NROWS, NCOLS = 3, 7                     # 21 charges laid out 3 x 7 (l = +10 .. -10)


def select_rows():
    """One stem per unique charge from scans 0015-0037 (first occurrence),
    ordered by descending l (+10 first, -10 last) -- matches Fig. 1."""
    rows, seen = [], set()
    for i in range(15, 38):
        s = f"{i:04d}"
        if s == "0026":                 # duplicate l=-1 acquisition; 0027 is kept
            continue
        l = L_MAP.get(s)
        if l is None or l in seen:
            continue
        seen.add(l)
        rows.append((l, s))
    rows.sort(key=lambda t: -t[0])
    return rows


def dfrft_eigenbasis(N):
    """Ordered Hermite-Gauss eigenvectors of the N-point DFT and their Hermite
    orders, from the Dickinson--Steiglitz commuting matrix S (real symmetric,
    tridiagonal with periodic corners). S commutes with the DFT, so its
    eigenvectors are the discrete Hermite-Gauss functions."""
    n = np.arange(N)
    S = np.diag(2.0 * np.cos(2.0 * np.pi * n / N) - 4.0)
    S += np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
    S[0, -1] = S[-1, 0] = 1.0
    _, V = np.linalg.eigh(S)                      # ascending eigenvalues
    V = V[:, ::-1]                                # descending -> Hermite order 0,1,2,...
    orders = np.arange(N, dtype=float)
    if N % 2 == 0:
        orders[-1] = N                            # even-N: highest vector is order N, not N-1
    return V, orders


def frft_matrix(V, orders, a):
    """N x N fractional-Fourier operator of order a: V diag((-i)^(a*order)) V^T."""
    phases = np.exp(-1j * np.pi / 2.0 * a * orders)
    return (V * phases[None, :]) @ V.T            # symmetric (V real)


def propagate(field, M):
    """Separable 2D fractional Fourier transform of a centred complex field."""
    g = np.fft.ifftshift(field)
    return np.fft.fftshift(M @ g @ M)             # M symmetric -> apply on both axes


def rgb_fixed(z, vmax):
    a = np.abs(z)
    v = np.clip((a / (vmax + 1e-30)) ** GAMMA, 0.0, 1.0)
    h = (np.angle(z) + np.pi) / (2.0 * np.pi)
    return hsv_to_rgb(np.stack([h, np.ones_like(v), v], -1))


def main():
    rows = select_rows()
    # aperture-plane mode-0 field for each charge (COM-centred to null the tilt)
    apertures, labels = [], []
    for l, stem in rows:
        P0 = com_center(load_probe(stem)[0][0:1])[0]
        apertures.append(to_fourier(P0))
        labels.append(l)
    N = apertures[0].shape[0]

    V, orders = dfrft_eigenbasis(N)
    avals = 4.0 * np.arange(NFRAMES) / NFRAMES     # 0 .. 4 (exclusive) -> seamless loop
    Ms = [frft_matrix(V, orders, a) for a in avals]

    # pass 1: per-panel brightness ceiling over the whole loop (no flicker)
    vmax = np.zeros(len(apertures))
    for M in Ms:
        for i, ap in enumerate(apertures):
            vmax[i] = max(vmax[i], np.abs(propagate(ap, M)).max())

    # --- figure: 3 x 7 panel grid + a slim propagation progress bar ---------
    fig = plt.figure(figsize=(11.2, 5.0))         # 1344 x 600 px at dpi 120 (even)
    gs = fig.add_gridspec(NROWS, NCOLS, left=0.006, right=0.994, top=0.90,
                          bottom=0.16, wspace=0.04, hspace=0.04)
    ims = []
    for idx, (ap, l) in enumerate(zip(apertures, labels)):
        ax = fig.add_subplot(gs[idx // NCOLS, idx % NCOLS])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("0.4")
            sp.set_linewidth(0.4)
        im = ax.imshow(rgb_fixed(propagate(ap, Ms[0]), vmax[idx]), interpolation="bilinear")
        ax.text(0.04, 0.96, rf"$\ell={l:+d}$", transform=ax.transAxes, ha="left", va="top",
                fontsize=8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.45))
        ims.append(im)

    title = fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=12, fontweight="bold")

    axp = fig.add_axes([0.18, 0.045, 0.64, 0.075])
    axp.set_xlim(-0.1, 4.1)
    axp.set_ylim(-1.6, 1.2)
    axp.axis("off")
    axp.hlines(0.4, 0, 4, color="0.6", lw=1.5, zorder=1)
    for xt, lab in [(0, "aperture"), (1, "sample"), (2, "detector"), (3, "sample"), (4, "aperture")]:
        axp.plot([xt], [0.4], "o", ms=5, color="0.55", zorder=2)
        axp.text(xt, -0.55, lab, ha="center", va="top", fontsize=8, color="0.3")
    marker, = axp.plot([0], [0.4], "o", ms=11, color="crimson", zorder=3)

    names = {0: "aperture", 1: "sample (real space)", 2: "detector",
             3: "sample (real space)", 4: "aperture"}

    out = os.path.join(FIG_DIR, "fig_frft_propagation.mp4")
    os.makedirs(FIG_DIR, exist_ok=True)
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000,
                          metadata=dict(title="FrFT probe propagation"),
                          extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, out, dpi=120):
        for k, (a, M) in enumerate(zip(avals, Ms)):
            for i, ap in enumerate(apertures):
                ims[i].set_data(rgb_fixed(propagate(ap, M), vmax[i]))
            marker.set_xdata([a])
            title.set_text(f"fractional Fourier order  a = {a:4.2f}     "
                           f"[{names[int(round(a)) % 4]}]")
            writer.grab_frame()
            if k in (0, NFRAMES // 4, NFRAMES // 2):      # verification stills
                fig.savefig(f"/tmp/frft_preview_{k:02d}.png", dpi=120)
    plt.close(fig)
    print(f"wrote {out}  ({NFRAMES} frames, {SECONDS}s @ {FPS}fps)")


if __name__ == "__main__":
    main()
