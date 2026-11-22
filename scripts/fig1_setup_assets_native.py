"""Textures for the Fig. 1a Blender render, from the native reconstruction of scan 1085 (control Z39).

Same outputs and geometry file as fig1_setup_assets.py (branch fig1-setup-render, stem 0036), but from
scan 1085 (+0.8 V, area 2, <l> = 15.8 hbar; native 192 x 192 detector, all 512 x 512 positions, end a):

- slice_a{a}.png   mode 0 (defocus and astigmatism removed, fig_probe_native.corrected) propagated with the
                   discrete fractional Fourier transform to order a (0 = aperture plane, 1 = specimen plane);
                   hue = phase, opacity = amplitude ** ALPHA_GAMMA above ALPHA_FLOOR
- mems_mask.png    the device opening (hole and needle) from the aperture-plane power of the 8 modes. With SEM set, the
                   colour is the SEM image of the device (MINEON, www.mineon.eu, results gallery image 2: 30 deg tilt,
                   500 x), un-tilted (1 / cos 30 deg along y), scaled so that its hole matches the beam hole and rotated so
                   that its needle lies along the needle of the data; the opacity stays the one of the data
- specimen.png     the reconstructed object phase of the scanned region (high-passed), with a faint scan grid
- detector.png     the measured frame at the marked scan position (as recorded, not inverted)
- assets.json      crop sizes, rms radii and the marked scan position

Opacity: the haze cut of the 0036 version (ALPHA_GAMMA 0.60, ALPHA_FLOOR 0.25) with a gain of 1.8, so the rings are
less transparent and the faint tails stay cut.

Run:  python fig1_setup_assets_native.py
      env: NPZ (folder with fast_1085_accurate_z39a.npz), FRAME (frame_1085_320_264.npy), OUT_DIR
"""
import json
import os
import sys

import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image
from scipy.ndimage import binary_opening, gaussian_filter, zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_frft_propagation import dfrft_eigenbasis, frft_matrix, propagate  # noqa: E402
from fig_probe_native import corrected  # noqa: E402

NPZ = os.environ["NPZ"]
FRAME = os.environ["FRAME"]
SEM = os.environ.get("SEM")    # optional SEM image of the device (see mems_mask)
SEM_HOLE = (1187.0, 1247.0, 168.0)   # hole centre y, x and radius along x (px) in the 2560 x 2560 SEM image
SEM_TILT_DEG = 30.0
OUT = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "typst", "figures",
                                             "fig1_setup"))
SCAN_ID, RUN = 1085, "z39a"
ORDERS = [0.0, 0.3, 0.6, 1.0, 1.4, 1.7]
ALPHA_GAMMA, ALPHA_FLOOR, ALPHA_GAIN = 0.60, 0.25, 1.8
SCAN = 512                    # scan positions per side
SCAN_POS = (320, 264)         # marked scan position (row, col), on a particle cluster; FRAME is taken here
TEX = 512
MEMBRANE_RGB = (0.27, 0.31, 0.62)
ELECTRODE_RGB = (0.93, 0.71, 0.30)


def rms_radius(z):
    i = np.abs(z) ** 2; yy, xx = np.indices(i.shape); t = i.sum()
    cy, cx = (yy * i).sum() / t, (xx * i).sum() / t
    return float(np.sqrt((((yy - cy) ** 2 + (xx - cx) ** 2) * i).sum() / t)), cy, cx


def crop(a, cy, cx, half):
    r0, k0 = int(round(cy)) - half, int(round(cx)) - half
    return a[r0:r0 + 2 * half, k0:k0 + 2 * half]


def resize(rgba, n=TEX):
    return Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA").resize((n, n), Image.LANCZOS)


def field_rgba(z):
    amp = np.abs(z) / (np.abs(z).max() + 1e-30)
    hue = (np.angle(z) + np.pi) / (2 * np.pi)
    rgb = hsv_to_rgb(np.stack([hue, np.ones_like(amp), np.ones_like(amp)], -1))
    alpha = np.clip(ALPHA_GAIN * (amp ** ALPHA_GAMMA - ALPHA_FLOOR) / (1 - ALPHA_FLOOR), 0, 1)
    return np.concatenate([rgb, alpha[..., None]], -1)


def slices(aperture):
    n = aperture.shape[0]; v, orders = dfrft_eigenbasis(n); meta = []
    for a in ORDERS:
        z = propagate(aperture, frft_matrix(v, orders, a))
        r, cy, cx = rms_radius(z)
        half = int(np.clip(round(2.6 * r), 10, n // 2 - 1))
        resize(field_rgba(crop(z, cy, cx, half))).save(os.path.join(OUT, f"slice_a{a:.1f}.png"))
        meta.append({"a": a, "rms_px": r, "half_px": half})
    return meta


def mems_mask(A, upsample=4, level=0.15, soft=0.04):
    power = gaussian_filter((np.abs(A) ** 2).sum(0), 1.0)
    power = zoom(power, upsample, order=3); power /= power.max()
    alpha = np.clip((level + soft / 2 - power) / soft, 0, 1)
    hole = power >= level
    yy, xx = np.indices(hole.shape); cy, cx = yy[hole].mean(), xx[hole].mean()
    radius = np.hypot(yy - cy, xx - cx)
    disc = radius <= np.percentile(radius[hole], 96.0)
    electrode = binary_opening(disc & ~hole, iterations=3 * upsample)
    from scipy.ndimage import label as cc_label
    lab, nlab = cc_label(electrode)        # keep the needle: the part that reaches closest to the hole centre
    if nlab > 1:
        best = min(range(1, nlab + 1), key=lambda k: radius[lab == k].min())
        electrode = lab == best
    rgba = np.ones((*hole.shape, 4)); rgba[..., :3] = MEMBRANE_RGB; rgba[electrode, :3] = ELECTRODE_RGB
    rgba[..., 3] = alpha
    if SEM:
        from scipy.ndimage import map_coordinates
        sem = np.asarray(Image.open(SEM).convert("L"), float) / 255.0
        r_data = np.percentile(radius[hole], 96.0)
        ey, ex = np.where(electrode); th_data = np.arctan2(ey.mean() - cy, ex.mean() - cx)   # needle direction
        sy0, sx0, r_sem = SEM_HOLE; th_sem = 0.0                                             # SEM needle points to +x
        sc = r_sem / r_data; ct = np.cos(SEM_TILT_DEG * np.pi / 180)
        dy, dx = (yy - cy) * sc, (xx - cx) * sc
        rot = th_sem - th_data
        uy = dx * np.sin(rot) + dy * np.cos(rot); ux = dx * np.cos(rot) - dy * np.sin(rot)
        g = map_coordinates(sem, [sy0 + uy * ct, sx0 + ux], order=1, mode="nearest")
        g = 0.15 + 0.85 * (g - np.percentile(g, 1)) / (np.percentile(g, 99.5) - np.percentile(g, 1))
        rgba[..., :3] = np.clip(g, 0, 1)[..., None] * np.array([0.92, 0.95, 1.0])
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").save(os.path.join(OUT, "mems_mask.png"))
    r, _, _ = rms_radius(np.sqrt(power))
    return {"hole_rms_px": r / upsample, "half_px": A.shape[-1] // 2}


def specimen(V, step_px, grid_every=32):
    """Object phase (Re V, high-passed) of the scanned region, with faint dots on every 32nd scan position."""
    n = V.shape[-1]; span = (SCAN - 1) * step_px; lo = int(round((n - span) / 2)); hi = int(round(lo + span))
    ph = V.real - gaussian_filter(V.real, 40.0); ph = ph[lo:hi, lo:hi]
    v0, v1 = np.percentile(ph, [1, 99.5])
    g = 0.12 + 0.80 * np.clip((ph - v0) / (v1 - v0), 0, 1)
    rgba = np.stack([g, g, g, np.ones_like(g)], -1); m = ph.shape[0]; st = (m - 1) / (SCAN - 1)
    for iy in range(0, SCAN, grid_every):
        for ix in range(0, SCAN, grid_every):
            y, x = int(round(iy * st)), int(round(ix * st))
            rgba[max(0, y - 1):y + 2, max(0, x - 1):x + 2, :3] = 0.95
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").resize((1024, 1024), Image.LANCZOS).save(
        os.path.join(OUT, "specimen.png"))
    return {"marked_uv": [SCAN_POS[1] / (SCAN - 1), 1 - SCAN_POS[0] / (SCAN - 1)]}


def detector():
    from scatterem.vis import colormap_for_role
    frame = np.clip(np.load(FRAME).astype(float), 0, None)
    v = np.sqrt(frame); v = np.clip(v / np.percentile(v, 99.7), 0, 1)
    resize(colormap_for_role("diffraction", background="dark").cmap(v)).save(os.path.join(OUT, "detector.png"))
    return {"counts": float(frame.sum())}


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(NPZ, f"fast_{SCAN_ID}_accurate_{RUN}.npz"), allow_pickle=True)
    r = corrected(z)
    dpx = 1.0 / (r["n"] * r["dk"]); step_px = json.loads(str(z["calib"]))["dr"] / dpx
    meta = {"scan": SCAN_ID, "run": RUN, "aberrations_removed": r["ab"],
            "orders": slices(r["Ac"][0]), "mems": mems_mask(r["Ac"][:8]),
            "specimen": specimen(z["object"][0, 0], step_px), "detector": detector(),
            "scan_position": list(SCAN_POS), "alpha_gamma": ALPHA_GAMMA, "alpha_floor": ALPHA_FLOOR,
            "alpha_gain": ALPHA_GAIN}
    json.dump(meta, open(os.path.join(OUT, "assets.json"), "w"), indent=2, default=float)
    print(json.dumps(meta, indent=1, default=float))


if __name__ == "__main__":
    main()
