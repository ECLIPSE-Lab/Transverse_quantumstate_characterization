"""Shared helpers for the figure-generating scripts.

Data convention: each reconstructed dataset is a `1p8mrad_no_vortex_{stem}_bh_recon.npz`
produced by `recon_iterative_bh.py` (scatterem repo), with keys:
  probe        (modes, 1, H, W) complex64 -- real-space CENTERED probe mode stack
  mode_powers  (modes,) float32           -- fractional mode powers
  object_amp / object_phase / losses / max_position_offset_px

Set DATA_DIR (env) to the folder holding the npz files; figures are written to
FIG_DIR (env, default ../typst/figures relative to this file, so the manuscript
includes them directly).
"""
from __future__ import annotations

import os

import numpy as np

# Default to the 8-physical-mode FLIP_K reconstruction set used throughout the
# paper (the earlier 4-mode recon_1p5mrad_batch over-estimates purity). Override
# with the DATA_DIR env var. Sign convention stays NEGATE_LMAP=1 (paper positive-gain).
DATA_DIR = os.environ.get(
    "DATA_DIR",
    "/mnt/data/raw/2025-05-24_vortex_data/descan_corrected/aberration_init/recon_8mode_flipk_local",
)
FIG_DIR = os.environ.get(
    "FIG_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "typst", "figures"),
)

# bright-field disk (aperture) radius in px on the 2-alpha padded 192 px grid --
# q_probe in pixel units; used to express spatial frequencies in aperture-radius units
R_BF_PX = 38.0

# device-programmed OAM charge per acquisition stem (1.5 mrad microprobe series);
# 0013/0014 are calibration stems without a programmed charge
L_MAP = {
    "0001": 9, "0002": 8, "0003": 7, "0004": 6, "0006": 5, "0007": 10, "0008": 4,
    "0009": 3, "0010": 2, "0011": 1, "0012": 0, "0013": None, "0014": None,
    "0015": 10, "0016": 9, "0017": 8, "0018": 7, "0019": 6, "0020": 5, "0021": 4,
    "0022": 3, "0023": 2, "0024": 1, "0025": 0, "0026": -1, "0027": -1, "0028": -2,
    "0029": -3, "0030": -4, "0031": -5, "0032": -6, "0033": -7, "0034": -8,
    "0035": -9, "0036": -10, "0037": 0, "0038": 0,
}
# Sign convention (settled 2026-07-31 -- DEFAULT IS NOW 0, was 1).
# The labels above are the ORIGINAL programmed charges, and they share sign with the
# applied differential bias by construction: V_diff = 0.1 * l_prog exactly
# (applied_voltages.csv; e.g. 0015 -> l=+10, V=+1.00 V; 0036 -> l=-10, V=-1.00 V).
# On the physical FLIP_K branch the sorter reports the delivered winding with L_SIGN=+1
# (fig_oam_sorter), and on the CURRENT 8-mode recon set that winding already shares sign
# with these original labels: <l> = +1.678(6) * l_prog, i.e. +16.78 +- 0.06 hbar/V,
# R^2 = 0.9997 -- the positive gain the paper reports (1.681, 16.81, 0.9991), to 0.2%.
# NEGATE_LMAP=1 was a workaround from the earlier CONJUGATE-branch reconstructions, whose
# stored winding had the opposite sign. Applied on top of the FLIP_K data it double-counts
# the flip and yields a spurious NEGATIVE gain (-1.678). Keep 0 unless you deliberately
# reconstruct on the conjugate branch. Magnitudes and |l| are unaffected either way; only
# the sign of every l label changes.
if os.environ.get("NEGATE_LMAP", "0") == "1":
    L_MAP = {k: (-v if v is not None else None) for k, v in L_MAP.items()}
STEMS = sorted(L_MAP.keys())


def stems_by_charge():
    """Stems ordered by programmed charge (ascending); unmapped calibration stems last."""
    return sorted(STEMS, key=lambda s: (L_MAP[s] is None, L_MAP[s] if L_MAP[s] is not None else 0))


def load_probe(stem: str, drop_junk: bool = None):
    """Return (modes (M,H,W) complex128, fractional mode powers (M,)) for one stem.

    By default drops the LAST probe mode -- the free "junk absorber" the radial-support
    reconstruction uses to soak up detector-based and other nonlocal edge artifacts -- so
    purity / mode-power / OAM are computed over the PHYSICAL modes only and their powers
    renormalized. Override per-call with drop_junk, or globally with env DROP_JUNK_MODE=0
    (e.g. for legacy recons that have no junk mode)."""
    if drop_junk is None:
        drop_junk = os.environ.get("DROP_JUNK_MODE", "1") == "1"
    d = np.load(os.path.join(DATA_DIR, f"1p8mrad_no_vortex_{stem}_bh_recon.npz"))
    P = d["probe"][:, 0].astype(np.complex128)
    pw = d["mode_powers"].astype(float)
    if drop_junk and P.shape[0] > 1:
        P, pw = P[:-1], pw[:-1]
    return P, pw / pw.sum()


def load_object(stem: str):
    """Return (object_phase, object_amp) as float arrays for one stem.

    The recons are now on the physical (FLIP_K, k -> -k) branch, so the stored object
    phase is already physical -- dense material (low transmission amplitude) sits at HIGH
    phase, i.e. corr(amp, phase) < 0, nanoparticles bright -- and is returned as-is.
    Legacy conjugate-branch recons stored the flipped sign and needed a global negation
    here; set env PHYSICAL_BRANCH=0 to restore that for those.
    """
    d = np.load(os.path.join(DATA_DIR, f"1p8mrad_no_vortex_{stem}_bh_recon.npz"))
    ph = d["object_phase"].astype(float)
    if os.environ.get("PHYSICAL_BRANCH", "1") != "1":
        ph = -ph
    return ph, d["object_amp"].astype(float)


def com_center(P: np.ndarray) -> np.ndarray:
    """Shift all modes together (subpixel Fourier phase ramp) so the total-intensity
    centre of mass lands at the array centre. P: (M, H, W) complex."""
    H, W = P.shape[-2:]
    inten = (np.abs(P) ** 2).sum(0)
    tot = inten.sum() + 1e-30
    cy = (np.arange(H)[:, None] * inten).sum() / tot
    cx = (np.arange(W)[None, :] * inten).sum() / tot
    dy, dx = H / 2 - cy, W / 2 - cx
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    ramp = np.exp(-2j * np.pi * (dy * ky + dx * kx))
    return np.fft.ifft2(np.fft.fft2(P, axes=(-2, -1)) * ramp, axes=(-2, -1))


def to_fourier(P: np.ndarray) -> np.ndarray:
    """Centered Fourier transform of each real-space-centered mode (aperture plane)."""
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(P, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def complex_to_rgb(z: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Domain coloring: hue = phase, brightness = |z| (gamma-compressed)."""
    from matplotlib.colors import hsv_to_rgb

    a = np.abs(z)
    v = (a / (a.max() + 1e-30)) ** gamma
    h = (np.angle(z) + np.pi) / (2 * np.pi)
    return hsv_to_rgb(np.stack([h, np.ones_like(v), v], -1))


def coherence_envelope(P: np.ndarray) -> np.ndarray:
    """Translationally averaged complex degree of coherence from a mode stack.

    Implements the coherence-envelope estimation of Thibault & Menzel,
    Nature 494, 68 (2013), Supplementary Eqs. (S23)-(S27):
        Gamma(x1,x2) = sum_k P_k(x1) P_k*(x2)          (mutual intensity)
        u_k(x)       = P_k(x) / sqrt(Gamma(x,x))
        gamma(dx)    = sum_k ((w u_k) star (w u_k))(dx) / (w star w)(dx)
    with star the (FFT-based) cross-correlation and w(x) an intensity-derived
    weight stabilizing the average. P: (M, H, W) complex (any common plane --
    pass real-space modes for the sample-plane envelope, to_fourier(P) for the
    aperture-plane envelope). Returns gamma, (H, W) complex, centered (dx = 0
    at the array center), |gamma| <= 1 with gamma(0) = 1.
    """
    inten = (np.abs(P) ** 2).sum(0)                       # Gamma(x,x)
    w = np.sqrt(inten)                                    # weight ~ amplitude
    u = P / np.sqrt(inten + 1e-30 * inten.max())[None]
    wu = w[None] * u

    def corr(a, b):
        fa = np.fft.fft2(a, axes=(-2, -1))
        fb = np.fft.fft2(b, axes=(-2, -1))
        return np.fft.fftshift(
            np.fft.ifft2(fa * np.conj(fb), axes=(-2, -1)), axes=(-2, -1)
        )

    num = corr(wu, wu).sum(0)
    den = corr(w[None], w[None])[0]
    gamma = num / (np.abs(den) + 1e-12 * np.abs(den).max())
    return gamma


def envelope_width(gamma: np.ndarray, level: float = 0.5) -> float:
    """Azimuthally averaged width (in px, HWHM*2) of |gamma| at `level`."""
    H, W = gamma.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(yy - cy, xx - cx).ravel()
    g = np.abs(gamma).ravel()
    rbin = np.round(r).astype(int)
    prof = np.bincount(rbin, g) / np.maximum(np.bincount(rbin), 1)
    below = np.nonzero(prof < level)[0]
    if len(below) == 0:
        return float(2 * prof.size)
    r0 = below[0]
    if r0 == 0:
        return 0.0
    # linear interp between the last point above and first below the level
    f = (prof[r0 - 1] - level) / (prof[r0 - 1] - prof[r0] + 1e-30)
    return float(2 * (r0 - 1 + f))


def panel_label(ax, letter: str, fontsize: int = 14):
    """Bold lowercase panel letter (a, b, ...) inset in the upper-left corner of
    `ax`, on a subtle semi-opaque white box so it stays legible over both plots
    and domain-colored image panels. The per-panel description lives in the
    figure caption; this only carries the letter that maps to it."""
    ax.text(0.025, 0.975, letter, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))


def savefig(fig, name: str, dpi: int = 200, pdf: bool = False, pad_inches: float = 0.1):
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    print(f"wrote {out}")
    if pdf:                                        # vector companion (resolution-independent)
        pout = os.path.splitext(out)[0] + ".pdf"
        fig.savefig(pout, bbox_inches="tight", pad_inches=pad_inches)
        print(f"wrote {pout}")
    return out
