"""Coherence envelopes of the native-sampling probes (port of fig_coherence.py to native_set).

Same estimator as fig_coherence.py: Thibault & Menzel, Nature 494, 68 (2013), SI Eqs. (S23)-(S27)
(common.coherence_envelope), applied to the COM-centred physical modes in the sample plane and in
the aperture plane. Width at |gamma| = 0.5 (common.envelope_width, azimuthal average).
Pure-vortex reference (dashed): the same estimator on one flat-disk mode of radius R = q_probe / dk
with the azimuthal phase exp(i <l> phi), at the measured mean OAM <l> of each scan and end.

Changes against fig_coherence.py:
  - input is native_set (12 scans now, 20 when the negative-bias runs exist), 8 physical modes;
  - x axis is the measured mean OAM <l> of each scan (native_set.oam), not a fit-predicted charge;
  - two reconstruction ends (a, b) per scan: points are the mean, bars the two ends;
  - all geometry from calib + alpha = 2.08 mrad (no R_BF_PX); real-space width in nm via 1/(N dk);
  - device-retracted scans are the round-beam references (open symbols).

Outputs: ../typst/figures/fig_coherence_native.{png,pdf}, coherence_native_numbers.json (this folder).
Run:  CUDA_VISIBLE_DEVICES="" python fig_coherence_native.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"axes.labelsize": 13, "axes.titlesize": 12, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 9.5})

import native_analysis as NA
from common import coherence_envelope, envelope_width, panel_label, savefig, to_fourier

HERE = os.path.dirname(os.path.abspath(__file__))
AREA = int(os.environ.get("AREA", "2"))          # specimen area: 2 = main text (default), 3 = SI
SUF = "" if AREA == 2 else f"_area{AREA}"
AREA_MARK = {2: "o", 3: "s"}


def crop_c(a, frac):
    H, W = a.shape[-2:]
    ry, rx = int(H * frac / 2), int(W * frac / 2)
    return a[H // 2 - ry:H // 2 + ry, W // 2 - rx:W // 2 + rx]


def pure_vortex_width(n, r_px, ell):
    yy, xx = np.mgrid[0:n, 0:n].astype(float) - n / 2.0
    psi = ((np.hypot(xx, yy) <= r_px) * np.exp(1j * ell * np.arctan2(yy, xx)))[None]
    return envelope_width(coherence_envelope(psi))


def main():
    rows, maps = [], {}
    for s in [s for s in NA.scans() if NA.NS.SCANS[s]["area"] == AREA]:
        per = []
        for e in "ab":
            d = NA.prepare(s, e)
            g = d["geom"]
            g_r = coherence_envelope(d["P"])
            g_f = coherence_envelope(to_fourier(d["P"]))
            w_r, w_f = envelope_width(g_r), envelope_width(g_f)
            w_p = pure_vortex_width(g["n"], g["r_px"], d["l_mean"])
            w_0 = envelope_width(coherence_envelope(to_fourier(d["P"][:1])))   # dominant mode alone (pure)
            per.append(dict(l=d["l_mean"], w_r_nm=w_r * g["px_real"] / 10, w_r_px=w_r,
                            w_f=w_f / g["r_px"], w_pure=w_p / g["r_px"], ratio=w_f / w_p,
                            w_mode0=w_0 / g["r_px"], ratio_mix_mode0=w_f / w_0,
                            purity=d["purity"], r_data=NA.aperture_radius_data(d["P"])))
            if e == "a":
                maps[s] = (np.abs(g_r), np.abs(g_f), g)
            print(f"{s}{e} {NA.label(d):>10} area {d['area']} <l>={d['l_mean']:+6.2f} "
                  f"w_r={per[-1]['w_r_nm']:.3f} nm  w_f={per[-1]['w_f']:.3f} q_p  "
                  f"pure={per[-1]['w_pure']:.3f}  ratio={per[-1]['ratio']:.2f}", flush=True)
        row = dict(scan=s, area=d["area"], V=d["V"], role=d["role"])
        for k in per[0]:
            v = np.array([p[k] for p in per])
            row[k] = float(v.mean()); row[k + "_ends"] = [float(x) for x in v]
        rows.append(row)

    g0 = maps[rows[0]["scan"]][2]
    dev = [r for r in rows if r["role"] != "out"]
    vor = [r for r in rows if r["role"] == "vortex"]
    out = [r for r in rows if r["role"] == "out"]
    A = lambda rr, k: np.array([r[k] for r in rr])
    corr = lambda rr, k: float(np.corrcoef(np.abs(A(rr, "l")), A(rr, k))[0, 1])
    ratios_ends = np.concatenate([r["ratio_ends"] for r in vor])
    num = dict(
        geometry=dict(alpha_mrad=NA.ALPHA * 1e3, lambda_A=NA.LAM, q_probe_inv_A=NA.Q_PROBE,
                      dk_inv_A=g0["dk"], aperture_radius_px_from_alpha=g0["r_px"],
                      aperture_radius_px_data_retracted=[r["r_data"] for r in out],
                      real_space_pixel_A=g0["px_real"], scan_step_A=g0["scan_step"], grid=g0["n"],
                      radius_note="q_probe and the pure-vortex disk use R = alpha/(lambda dk); "
                                  "the data value is the area radius of |A|^2 > 0.3 max"),
        scans=rows,
        real_width_nm_all=[float(A(rows, "w_r_nm").min()), float(A(rows, "w_r_nm").max())],
        real_width_px_all=[float(A(rows, "w_r_px").min()), float(A(rows, "w_r_px").max())],
        real_width_nm_device_in=[float(A(dev, "w_r_nm").min()), float(A(dev, "w_r_nm").max())],
        real_width_nm_retracted=[r["w_r_nm"] for r in out],
        fourier_width_qprobe_vortex_range=[float(A(vor, "w_f").min()), float(A(vor, "w_f").max())],
        fourier_width_qprobe_at_min_abs_l_vortex=dict(
            l=vor[int(np.argmin(np.abs(A(vor, "l"))))]["l"], w=vor[int(np.argmin(np.abs(A(vor, "l"))))]["w_f"]),
        fourier_width_qprobe_at_max_abs_l_vortex=dict(
            l=vor[int(np.argmax(np.abs(A(vor, "l"))))]["l"], w=vor[int(np.argmax(np.abs(A(vor, "l"))))]["w_f"]),
        fourier_width_qprobe_zero_bias=[r["w_f"] for r in rows if r["role"] == "zero"],
        fourier_width_qprobe_retracted=[r["w_f"] for r in out],
        pure_width_qprobe_retracted=[r["w_pure"] for r in out],
        pure_width_qprobe_at_max_abs_l=vor[int(np.argmax(np.abs(A(vor, "l"))))]["w_pure"],
        ratio_to_pure_vortex_mean=float(ratios_ends.mean()), ratio_to_pure_vortex_sd=float(ratios_ends.std()),
        ratio_to_pure_note="vortex scans only, both ends pooled (mean, sd)",
        ratio_to_pure_device_in_mean=float(np.concatenate([r["ratio_ends"] for r in dev]).mean()),
        ratio_to_pure_device_in_sd=float(np.concatenate([r["ratio_ends"] for r in dev]).std()),
        ratio_to_pure_retracted=[r["ratio"] for r in out],
        corr_fourier_width_vs_abs_l_device_in=corr(dev, "w_f"),
        corr_fourier_width_vs_abs_l_all=corr(rows, "w_f"),
        corr_real_width_vs_abs_l_device_in=corr(dev, "w_r_nm"),
        corr_ratio_vs_abs_l_vortex=corr(vor, "ratio"),
        corr_fourier_width_vs_abs_l_device_in_by_area={a: corr([r for r in dev if r["area"] == a], "w_f")
                                                        for a in sorted({r["area"] for r in dev})},
        corr_fourier_width_vs_abs_l_vortex_by_area={a: corr([r for r in vor if r["area"] == a], "w_f")
                                                     for a in sorted({r["area"] for r in vor})},
        corr_ratio_vs_abs_l_vortex_by_area={a: corr([r for r in vor if r["area"] == a], "ratio")
                                            for a in sorted({r["area"] for r in vor})},
        ratio_mixture_to_mode0_device_in=[float(A(dev, "ratio_mix_mode0").min()), float(A(dev, "ratio_mix_mode0").max())],
        ratio_mixture_to_mode0_vortex=[float(A(vor, "ratio_mix_mode0").min()), float(A(vor, "ratio_mix_mode0").max())],
        ratio_mixture_to_mode0_zero_bias=[r["ratio_mix_mode0"] for r in rows if r["role"] == "zero"],
        corr_ratio_mix_mode0_vs_abs_l_device_in=corr(dev, "ratio_mix_mode0"),
        mode0_width_qprobe_device_in=[float(A(dev, "w_mode0").min()), float(A(dev, "w_mode0").max())],
        ratio_mix_mode0_note="aperture-plane width of the mixture / width of the dominant mode alone (pure)",
        area=AREA, n_scans=len(rows), n_device_in=len(dev),
    )
    with open(os.path.join(HERE, f"coherence_native_numbers{SUF}.json"), "w") as f:
        json.dump(num, f, indent=1)
    print(json.dumps({k: v for k, v in num.items() if k != "scans"}, indent=1))

    # ---------------- figure ----------------
    a2 = {r["V"]: r["scan"] for r in rows}
    has_neg = any(v is not None and v < 0 for v in a2)
    pref = [None, -1.0, -0.6, 0.0, 0.6, 1.0] if has_neg else [None, 0.0, 0.4, 0.6, 0.8, 1.0]
    reps = [a2[v] for v in pref if v in a2]
    rmap = {r["scan"]: r for r in rows}
    n = len(reps)
    fig = plt.figure(figsize=(2.35 * n + 0.8, 8.4))
    gs = fig.add_gridspec(3, n, height_ratios=(1, 1, 1.25), hspace=0.42, wspace=0.08)
    FR_R, FR_F = 0.10, 0.75
    for j, s in enumerate(reps):
        er, ef, g = maps[s]
        er, ef = crop_c(er, FR_R), crop_c(ef, FR_F)
        hr = er.shape[0] / 2 * g["px_real"] / 10           # nm
        hf = ef.shape[0] / 2 / g["r_px"]                    # q_probe
        axr, axf = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        axr.imshow(er, cmap="magma", vmin=0, vmax=1, extent=(-hr, hr, -hr, hr))
        axf.imshow(ef, cmap="magma", vmin=0, vmax=1, extent=(-hf, hf, -hf, hf))
        r = rmap[s]
        name = "retracted" if r["role"] == "out" else ("0 V" if r["V"] == 0 else f"{r['V']:+.1f} V")
        axr.set_title(f"{name}\n" + rf"$\langle\ell\rangle = {r['l'] + 0.0:+.1f}$".replace("-0.0", "+0.0"), fontsize=11)
        for ax in (axr, axf):
            ax.tick_params(labelsize=8)
        axr.set_xlabel(r"$\Delta x$ (nm)", fontsize=10)
        axf.set_xlabel(r"$\Delta k / q_\mathrm{probe}$", fontsize=10)
        if j == 0:
            panel_label(axr, "a", 12); panel_label(axf, "b", 12)
            axr.set_ylabel(r"$|\bar\gamma(\Delta x)|$" + "\n" + r"$\Delta x$ (nm)", fontsize=11)
            axf.set_ylabel(r"$|\bar\gamma(\Delta k)|$" + "\n" + r"$\Delta k / q_\mathrm{probe}$", fontsize=11)
        else:
            axr.set_yticklabels([]); axf.set_yticklabels([])

    sub = gs[2, :].subgridspec(1, 2, wspace=0.28)
    axw, axw2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    for r in rows:
        mk = AREA_MARK[r["area"]]
        fill = r["role"] != "out"
        xe = np.ptp(r["l_ends"]) / 2
        axw.errorbar(r["l"], r["w_r_nm"], xerr=xe, yerr=np.ptp(r["w_r_nm_ends"]) / 2, fmt=mk, color="C0",
                     mfc="C0" if fill else "white", ms=6, capsize=2, lw=1)
        axw2.errorbar(r["l"], r["w_f"], xerr=xe, yerr=np.ptp(r["w_f_ends"]) / 2, fmt=mk, color="C1",
                      mfc="C1" if fill else "white", ms=6, capsize=2, lw=1)
    # pure-vortex reference as a curve over the measured <l> range
    lmin, lmax = min(A(rows, "l").min(), 0), A(rows, "l").max()
    lg = np.unique(np.concatenate([np.linspace(lmin, lmax, 80), [0.0]]))
    wpure = np.array([pure_vortex_width(g0["n"], g0["r_px"], l) for l in lg]) / g0["r_px"]
    axw2.plot(lg, wpure, "--", color="0.45", lw=1.4)
    shd = os.path.join(HERE, "shadow_reference_native.npz")      # from shadow_reference_native.py
    if os.path.exists(shd):
        z = np.load(shd)
        m = np.isin(z["scan"], [r["scan"] for r in rows])
        axw2.plot(z["l"][m], z["w_shadow_l"][m], "x", color="0.3", ms=6, mew=1.2)
    axw2.set_yscale("log")
    for ax in (axw, axw2):
        ax.set_xlabel(r"measured mean OAM $\langle\ell\rangle$")
        ax.grid(alpha=0.3, which="both")
    axw.set_ylabel("sample-plane width\n" + r"at $|\bar\gamma| = 0.5$ (nm)")
    axw2.set_ylabel("aperture-plane width\n" + r"at $|\bar\gamma| = 0.5$ ($q_\mathrm{probe}$)")
    axw.set_ylim(0, 1.0)
    panel_label(axw, "c", 12); panel_label(axw2, "d", 12)
    from matplotlib.lines import Line2D
    mk = AREA_MARK[AREA]
    h = [Line2D([], [], marker=mk, color="0.3", ls="", label="device inserted"),
         Line2D([], [], marker=mk, color="0.3", mfc="white", ls="", label="device retracted")]
    axw.legend(handles=h, loc="lower right", framealpha=0.9)
    axw2.legend(handles=[Line2D([], [], color="0.45", ls="--", label="pure vortex, flat aperture"),
                         Line2D([], [], color="0.3", marker="x", ls="", label="pure vortex, measured support")],
                loc="upper right", framealpha=0.9)
    savefig(fig, f"fig_coherence_native{SUF}.png", pdf=True, pad_inches=0.2)


if __name__ == "__main__":
    main()
