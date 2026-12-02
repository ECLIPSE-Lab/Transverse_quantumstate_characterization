"""Mixed-state SSB SSNR, D_coh, DQE and dose-to-SNR of the native-sampling probes (port of fig_ssnr.py).

Same estimators and normalisations as fig_ssnr.py (see its docstring and paper Eqs. ssbctf, gammarho,
ssnrmixed, doseinvert):
    Gamma_m(q,k) = psi_m*(k) psi_m(k-q) - psi_m(k) psi_m*(k+q)   (aperture-plane modes carrying their power)
    L_rho = 1/2 sum_k |sum_m Gamma_m|,  L_up = 1/2 sum_k sum_m |Gamma_m|
    SSNR_rho = L_rho / sqrt(L_up / 2),  D_coh = L_rho / L_up,  DQE = SSNR^2 / 4,
    E = int DQE d^2q (radial sum with 2 pi q dq, q in q_probe units),
    N(q) = SNR0^2 / (4 phi0^2 DQE),  D(q) = N (2q)^2.
Modes: COM-centred, aperture plane, masked to |k| <= R + 1.5 px, total power normalised to 1.
Coherent reference: dominant mode alone, renormalised to unit power.

Changes against fig_ssnr.py:
  - input native_set (8 physical modes, 288 grid, both ends a/b; mean and spread over the ends);
  - geometry from calib: R = q_probe / dk with q_probe = alpha / lambda, alpha = 2.08 mrad
    (old: R_BF_PX = 38 and ALPHA_RAD = 1.5e-3 in the fluence conversion; both replaced);
  - the overlap sums run on the aperture support box only (Gamma(q,k) = 0 unless psi(k) != 0), in
    complex64 on the CPU (FP64=1: complex128; sums accumulate in float64), and use L(-q) = L(q) (|Gamma(-q,k)| = |Gamma(q,k)|); this gives the same
    numbers as the full padded roll, without wrap-around (checked on the ideal disk at start-up);
  - the holography separation is set physically (d = 10 nm) through the real-space pixel 1/(N_pad dk);
  - x axis is the measured mean OAM <l> (native_set.oam); the device-retracted scans are the
    round-beam references (old: separate reference scans, not in the figure).

Outputs: ../typst/figures/fig_ssnr_native.{png,pdf}, ssnr_native_numbers.json, ssnr_native_cache.npz (this folder).
Run:  CUDA_VISIBLE_DEVICES="" python fig_ssnr_native.py      (REDO=1 recomputes the cache)
"""
import json
from matplotlib.lines import Line2D as _L2D
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import native_analysis as NA
from common import panel_label, savefig, to_fourier

HERE = os.path.dirname(os.path.abspath(__file__))
AREA = int(os.environ.get("AREA", "2"))          # specimen area: 2 = main text (default), 3 = SI
SUF = "" if AREA == 2 else f"_area{AREA}"
CACHE = os.path.join(HERE, "ssnr_native_cache.npz")
QMAX = 2.0
MASK_MARGIN = 1.5
SNR0, PHI0 = 5.0, 0.1
HOLO_D_A = 100.0            # two-probe separation, 10 nm
DTYPE = torch.complex64 if os.environ.get("FP64", "0") != "1" else torch.complex128
torch.set_num_threads(int(os.environ.get("NTHREADS", "12")))


# ---------------------------------------------------------------- overlap sums
def overlap_sums(psi, qmax, chunk=48):
    """psi (M, S, S) complex aperture-plane modes on the support box (power in the norm).
    Returns L_rho, L_up (2qmax+1)^2 and the per-mode L_m (M, 2qmax+1, 2qmax+1)."""
    M, S, _ = psi.shape
    P = torch.zeros((M, S + 2 * qmax, S + 2 * qmax), dtype=DTYPE)
    P[:, qmax:qmax + S, qmax:qmax + S] = torch.as_tensor(psi)
    p0 = P[:, qmax:qmax + S, qmax:qmax + S]
    n = 2 * qmax + 1
    Lr = np.zeros((n, n)); Lm = np.zeros((M, n, n))
    for qy in range(0, qmax + 1):
        wm = P[:, qmax - qy:qmax - qy + S, :].unfold(-1, S, 1)    # (M,S,n,S): window j -> start j
        wp = P[:, qmax + qy:qmax + qy + S, :].unfold(-1, S, 1)
        qxs = np.arange(-qmax, qmax + 1) if qy > 0 else np.arange(0, qmax + 1)
        for c in range(0, len(qxs), chunk):
            qx = qxs[c:c + chunk]
            sm = wm[:, :, torch.as_tensor(qmax - qx), :]           # psi(k-q)
            sp = wp[:, :, torch.as_tensor(qmax + qx), :]           # psi(k+q)
            g = p0.conj()[:, :, None, :] * sm - p0[:, :, None, :] * sp.conj()   # (M,S,nq,S)
            Lr[qmax + qy, qmax + qx] = 0.5 * g.sum(0).abs().double().sum((0, 2)).numpy()
            Lm[:, qmax + qy, qmax + qx] = 0.5 * g.abs().double().sum((1, 3)).numpy()
    # L(-q) = L(q)
    Lr = np.maximum(Lr, Lr[::-1, ::-1]); Lm = np.maximum(Lm, Lm[:, ::-1, ::-1])
    return Lr, Lm.sum(0), Lm


def radial_profile(img):
    n = img.shape[-1]; c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.round(np.hypot(yy - c, xx - c)).astype(int).ravel()
    cnt = np.maximum(np.bincount(r), 1)
    if img.ndim == 2:
        return (np.bincount(r, img.ravel()) / cnt)[:c + 1]
    return np.stack([(np.bincount(r, a.ravel()) / cnt)[:c + 1] for a in img])


def box(A, rmask):
    """Crop centred aperture-plane modes to the support box and mask |k| <= rmask; unit total power."""
    n = A.shape[-1]; h = int(np.ceil(rmask)) + 1; c = n // 2
    B = A[..., c - h:c + h + 1, c - h:c + h + 1].copy()
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    B *= (np.hypot(yy, xx) <= rmask)
    return B / np.sqrt((np.abs(B) ** 2).sum())


def ref_profile(ap, qmax):
    Lr, _, _ = overlap_sums(ap[None], qmax)
    return np.sqrt(2 * radial_profile(Lr))


def references(R, dk, qmax):
    rmask = R + MASK_MARGIN; h = int(np.ceil(rmask)) + 1
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]; rr = np.hypot(yy, xx)
    disk = (rr <= R).astype(complex); disk /= np.sqrt((np.abs(disk) ** 2).sum())
    defoc = (rr <= R) * np.exp(1j * 2 * np.pi * (rr / R) ** 2); defoc /= np.sqrt((np.abs(defoc) ** 2).sum())
    # holography: two point probes d apart in real space -> aperture (old construction, physical d)
    npad = 2 * (h + qmax) + 2
    sep = HOLO_D_A * npad * dk                                     # px on the npad real-space grid
    real = np.zeros((npad, npad), complex); c = npad // 2
    real[c, c] = 1.0; real[c, c + int(round(sep))] = 1.0
    ap = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(real)))[c - h:c + h + 1, c - h:c + h + 1]
    ap = ap * (rr <= R); ap /= np.sqrt((np.abs(ap) ** 2).sum())
    return dict(ideal=ref_profile(disk, qmax), defocus=ref_profile(defoc, qmax),
                holo=ref_profile(ap, qmax), holo_sep_px=float(sep), holo_sep_A=float(round(sep) / (npad * dk)))


def selfcheck(R, qmax):
    """Box method vs the old full padded torch.roll on a random 2-mode stack (small qmax)."""
    rng = np.random.default_rng(0); h = int(np.ceil(R + MASK_MARGIN)) + 1
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    m = (np.hypot(yy, xx) <= R)
    psi = (rng.normal(size=(2, 2 * h + 1, 2 * h + 1)) + 1j * rng.normal(size=(2, 2 * h + 1, 2 * h + 1))) * m
    q = 6
    Lr, Lu, _ = overlap_sums(psi, q)
    pad = np.zeros((2, 2 * h + 1 + 4 * q, 2 * h + 1 + 4 * q), complex); pad[:, 2 * q:-2 * q, 2 * q:-2 * q] = psi
    for qy, qx in [(0, 3), (2, -5), (-4, 1), (6, 6)]:
        sm = np.roll(pad, (qy, qx), (-2, -1)); sp = np.roll(pad, (-qy, -qx), (-2, -1))
        g = pad.conj() * sm - pad * sp.conj()
        a, b = 0.5 * np.abs(g.sum(0)).sum(), 0.5 * np.abs(g).sum()
        assert np.allclose([a, b], [Lr[q + qy, q + qx], Lu[q + qy, q + qx]], rtol=1e-5), (qy, qx)
    print("self-check: box overlap sums == padded-roll overlap sums")


# ---------------------------------------------------------------- compute
def compute():
    scans = NA.scans()
    d0 = NA.prepare(scans[0], "a"); g = d0["geom"]
    R, dk = g["r_px"], g["dk"]; qmax = int(np.ceil(QMAX * R)); rmask = R + MASK_MARGIN
    selfcheck(R, qmax)
    t = time.time(); refs = references(R, dk, qmax); print(f"references {time.time() - t:.0f}s", flush=True)
    rec = []
    for s in scans:
        for e in "ab":
            t = time.time()
            d = d0 if (s, e) == (scans[0], "a") else NA.prepare(s, e)
            B = box(to_fourier(d["P"]), rmask)
            Lr, Lu, Lm = overlap_sums(B, qmax)
            r_rho, r_up, r_m0 = radial_profile(Lr), radial_profile(Lu), radial_profile(Lm[0])
            p0 = float((np.abs(B[0]) ** 2).sum())
            eps = 1e-12 * r_up.max()
            rec.append(dict(scan=s, end=e, area=d["area"], V=np.nan if d["V"] is None else d["V"], role=d["role"],
                            l=d["l_mean"], purity=d["purity"], p0=float(d["p"][0]),
                            ssnr_mix=np.sqrt(2.0) * r_rho / np.sqrt(r_up + eps), dcoh=r_rho / (r_up + eps),
                            ssnr_coh=np.sqrt(2 * r_m0 / p0)))
            print(f"{s}{e} {NA.label(d):>10} <l>={d['l_mean']:+6.2f}  {time.time() - t:.0f}s", flush=True)
    out = {k: np.array([r[k] for r in rec]) for k in rec[0]}
    out.update({f"ssnr_{k}": v for k, v in refs.items() if not k.startswith("holo_")},
               holo_sep_px=refs["holo_sep_px"], holo_sep_A=refs["holo_sep_A"],
               q_frac=np.arange(qmax + 1) / R, r_px=R, dk=dk, alpha=NA.ALPHA, lam=NA.LAM,
               r_data=NA.aperture_radius_data(d0["P"]))
    np.savez(CACHE, **out)
    return dict(np.load(CACHE, allow_pickle=True))


# ---------------------------------------------------------------- figure + numbers
def main():
    d = dict(np.load(CACHE, allow_pickle=True)) if os.path.exists(CACHE) and not os.environ.get("REDO") else None
    if d is None or sorted(set(d["scan"].tolist())) != sorted(NA.scans()):
        d = compute()
    # <l> always from the current native_set.oam default (cheap), not from the cache
    import native_set as NS
    d["l"] = np.array([float((lambda r: (r[0] * r[1]).sum())(NS.oam(NS.load(int(s), str(e))["Q"])))
                       for s, e in zip(d["scan"], d["end"])])
    # keep only the scans of the chosen specimen area (the cache holds all areas)
    keep = d["area"] == AREA
    nrow = len(keep)
    shd = os.path.join(HERE, "shadow_reference_native.npz")      # from shadow_reference_native.py
    z = None
    if os.path.exists(shd):
        z = dict(np.load(shd))
        assert list(z["scan"]) == list(d["scan"]) and list(z["end"]) == list(d["end"])
        z = {k: (v[keep] if np.ndim(v) and len(v) == nrow else v) for k, v in z.items()}
    d = {k: (v[keep] if np.ndim(v) and len(v) == nrow else v) for k, v in d.items()}
    q = d["q_frac"]; dq = q[1] - q[0]; w2d = 2 * np.pi * q * dq
    eff = lambda s: ((s ** 2 / 4) * w2d).sum(-1)
    dqe_mix = d["ssnr_mix"] ** 2 / 4
    E_mix, E_coh = eff(d["ssnr_mix"]), eff(d["ssnr_coh"])
    E_ideal, E_def, E_holo = (float(eff(d[k])) for k in ("ssnr_ideal", "ssnr_defocus", "ssnr_holo"))
    role, scan, end = d["role"], d["scan"], d["end"]

    # per-scan means over ends
    us = list(dict.fromkeys(scan.tolist()))
    def per_scan(x):
        return np.array([x[scan == s].mean(0) for s in us]), np.array([x[scan == s] for s in us])
    l_m, l_e = per_scan(d["l"]); Em, Em_e = per_scan(E_mix); Ec, Ec_e = per_scan(E_coh)
    srole = np.array([role[scan == s][0] for s in us]); sarea = np.array([d["area"][scan == s][0] for s in us])
    sV = np.array([d["V"][scan == s][0] for s in us])
    vor, out_, zero = srole == "vortex", srole == "out", srole == "zero"
    band = (q > 0.05) & (q < 1.9)

    # best delivered vortex (decision 20 Nov 2026): among the vortex scans with a reportable purity
    # (fig_purity_z42.py outputs), the one with the highest delivered (mixed) SSNR gain over the ideal
    # aperture at 0.1 q_probe, end mean. A scan whose ends disagree or that has no bound is not chosen.
    pj = os.path.join(HERE, "..", "typst", "figures", "purity_z42_numbers.json")
    rep = {r["scan"] for r in json.load(open(pj))["scans"] if r["reportable"]}
    cand = vor & np.array([s in rep for s in us])
    assert cand.any(), f"no reportable vortex scan on area {AREA}"
    i01 = int(np.argmin(np.abs(q - 0.1)))
    g01 = np.array([(d["ssnr_mix"][scan == s].mean(0) / d["ssnr_ideal"])[i01] for s in us])
    ib = int(np.arange(len(us))[cand][np.argmax(g01[cand])])
    sb = us[ib]; jb = np.where(scan == sb)[0]                 # its two ends
    best_mix = d["ssnr_mix"][jb].mean(0); best_coh = d["ssnr_coh"][jb].mean(0)
    nres = lambda dqe: SNR0 ** 2 / (4 * PHI0 ** 2 * np.maximum(dqe, 1e-9))
    N_best, N_ideal = nres(best_mix ** 2 / 4), nres(d["ssnr_ideal"] ** 2 / 4)
    at = lambda a, x: float(a[int(np.argmin(np.abs(q - x)))])
    ratio = N_ideal / N_best
    sel = (q > 0.02) & (q < 1.5)
    cr = q[sel][np.where(np.diff(np.sign(ratio[sel] - 1.0)))[0]]
    # crossover per vortex scan (mixed vs ideal), for a range
    cross_all = []
    for s in np.array(us)[vor]:
        rr = (d["ssnr_mix"][scan == s].mean(0) / d["ssnr_ideal"])[sel]
        c = q[sel][np.where(np.diff(np.sign(rr - 1.0)))[0]]
        cross_all.append(float(c[0]) if len(c) else float("nan"))
    fl = lambda N, x: at(N, x) * (2 * x * NA.Q_PROBE) ** 2
    # low-q gain over the ideal aperture for every state (is it vortex-specific?)
    low_q = {}
    for rl in ("out", "zero", "vortex"):
        ss = np.array(us)[srole == rl]
        mixr = [at(d["ssnr_mix"][scan == s].mean(0) / d["ssnr_ideal"], 0.1) for s in ss]
        cohr = [at(d["ssnr_coh"][scan == s].mean(0) / d["ssnr_ideal"], 0.1) for s in ss]
        crs = []
        for s in ss:
            rr = (d["ssnr_mix"][scan == s].mean(0) / d["ssnr_ideal"])[sel]
            c = q[sel][np.where(np.diff(np.sign(rr - 1.0)))[0]]
            crs.append(float(c[0]) if len(c) else None)
        low_q[rl] = dict(scans=[int(s) for s in ss], ssnr_mix_over_ideal_at_0p1=mixr,
                         ssnr_coh_over_ideal_at_0p1=cohr, crossover_mixed_vs_ideal_qprobe=crs)
    dcoh_band = np.array([np.median(x[band]) for x in d["dcoh"]])
    dcoh_01 = np.array([at(x, 0.1) for x in d["dcoh"]])

    def rng(x): return [float(np.min(x)), float(np.max(x))]
    num = dict(
        geometry=dict(alpha_mrad=NA.ALPHA * 1e3, lambda_A=NA.LAM, q_probe_inv_A=NA.Q_PROBE, dk_inv_A=float(d["dk"]),
                      aperture_radius_px_from_alpha=float(d["r_px"]), aperture_radius_px_data_first_scan=float(d["r_data"]),
                      mask_radius_px=float(d["r_px"]) + MASK_MARGIN, qmax_px=int(len(q) - 1),
                      defocus_2DOF_um=2 * NA.LAM / NA.ALPHA ** 2 / 1e4, holo_sep_A=float(d["holo_sep_A"]),
                      holo_first_passband_qprobe=float(1 / d["holo_sep_A"] / NA.Q_PROBE)),
        area=AREA, eff_ideal=E_ideal, eff_defocus=E_def, eff_holo=E_holo,
        eff_defocus_over_ideal=E_def / E_ideal, eff_holo_over_ideal=E_holo / E_ideal,
        best_coherent_vortex=dict(rule="highest delivered SSNR gain at 0.1 q_probe among vortex scans with a reportable purity",
                                  gain01_mix=float(g01[ib]),
                                  candidates=[int(s) for s in np.array(us)[cand]], scan=int(sb), V=float(sV[ib]), area=int(sarea[ib]), l=float(l_m[ib]),
                                  eff_coh_over_ideal=float(Ec[ib] / E_ideal), eff_coh_over_ideal_ends=(Ec_e[ib] / E_ideal).tolist(),
                                  eff_mix_over_ideal=float(Em[ib] / E_ideal)),
        coherent_vortex_eff_over_ideal_range=rng(Ec[vor] / E_ideal),
        mixed_vortex_eff_over_ideal_range=rng(Em[vor] / E_ideal),
        mixed_vortex_eff_over_ideal_range_ends=rng(Em_e[vor] / E_ideal),
        mixed_zero_bias_eff_over_ideal=(Em[zero] / E_ideal).tolist(),
        purification_gain_vortex_median=float(np.median(Ec[vor] / Em[vor])),
        purification_gain_vortex_range=rng(Ec[vor] / Em[vor]),
        dcoh_band_median_vortex_range=rng(np.array([dcoh_band[scan == s].mean() for s in np.array(us)[vor]])),
        dcoh_band_note="median of D_coh(q) over 0.05 < q/q_probe < 1.9, mean of ends; range over vortex scans",
        dcoh_band_quantiles_vortex_10_90=[float(np.percentile(np.concatenate([x[band] for x in d["dcoh"][role == "vortex"]]), p)) for p in (10, 90)],
        dcoh_at_0p1_qprobe_vortex_range=rng(np.array([dcoh_01[scan == s].mean() for s in np.array(us)[vor]])),
        retracted=dict(scans=[int(s) for s in np.array(us)[out_]], p0=[float(d["p0"][scan == s].mean()) for s in np.array(us)[out_]],
                       purity=[float(d["purity"][scan == s].mean()) for s in np.array(us)[out_]],
                       dcoh_band_median=[float(dcoh_band[scan == s].mean()) for s in np.array(us)[out_]],
                       dcoh_at_0p1_qprobe=[float(dcoh_01[scan == s].mean()) for s in np.array(us)[out_]],
                       eff_mix_over_ideal=(Em[out_] / E_ideal).tolist(), eff_coh_over_ideal=(Ec[out_] / E_ideal).tolist()),
        zero_bias=dict(scans=[int(s) for s in np.array(us)[zero]], eff_mix_over_ideal=(Em[zero] / E_ideal).tolist(),
                       dcoh_band_median=[float(dcoh_band[scan == s].mean()) for s in np.array(us)[zero]]),
        low_q_ssnr_ratio=low_q,
        corr_mixed_eff_vs_abs_l_vortex=float(np.corrcoef(np.abs(l_m[vor]), Em[vor])[0, 1]),
        corr_coh_eff_vs_abs_l_vortex=float(np.corrcoef(np.abs(l_m[vor]), Ec[vor])[0, 1]),
        dose=dict(snr0=SNR0, phi0=PHI0, n_floor=SNR0 ** 2 / (4 * PHI0 ** 2),
                  crossover_best_mixed_vs_ideal_qprobe=float(cr[0]) if len(cr) else None,
                  crossover_vortex_range_qprobe=[float(np.nanmin(cross_all)), float(np.nanmax(cross_all))],
                  best_cheaper_at_0p1=at(ratio, 0.1), best_costlier_at_0p8=1 / at(ratio, 0.8),
                  fluence_0p1=dict(best_mixed=fl(N_best, 0.1), ideal=fl(N_ideal, 0.1)),
                  fluence_0p8=dict(best_mixed=fl(N_best, 0.8), ideal=fl(N_ideal, 0.8)),
                  period_A_at_0p1=1 / (0.1 * NA.Q_PROBE), period_A_at_0p8=1 / (0.8 * NA.Q_PROBE)),
        scans=[dict(scan=int(s), area=int(a), V=None if np.isnan(v) else float(v), role=str(r), l=float(l),
                    l_ends=le.tolist(), eff_mix_over_ideal=float(em / E_ideal), eff_mix_ends=(eme / E_ideal).tolist(),
                    eff_coh_over_ideal=float(ec / E_ideal), eff_coh_ends=(ece / E_ideal).tolist(),
                    dcoh_band_median=float(dcoh_band[scan == s].mean()), dcoh_0p1=float(dcoh_01[scan == s].mean()))
               for s, a, v, r, l, le, em, eme, ec, ece in zip(us, sarea, sV, srole, l_m, l_e, Em, Em_e, Ec, Ec_e)],
    )
    with open(os.path.join(HERE, f"ssnr_native_numbers{SUF}.json"), "w") as f:
        json.dump(num, f, indent=1)
    print(json.dumps({k: v for k, v in num.items() if k != "scans"}, indent=1))
    for r in num["scans"]:
        print(r["scan"], r["role"], r["V"], f"<l>={r['l']:+.1f} mix/ideal={r['eff_mix_over_ideal']:.3f} "
              f"coh/ideal={r['eff_coh_over_ideal']:.3f} Dcoh={r['dcoh_band_median']:.3f}")

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(12.5, 13.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.30, wspace=0.22)
    ax1, ax2, ax3, ax4 = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    ax5 = fig.add_subplot(gs[2, :])
    cmap = plt.cm.coolwarm
    lv = d["l"]; L = max(np.abs(lv).max(), 1)
    norm = plt.Normalize(-L, L)
    col = lambda l: cmap(norm(l))
    for i in range(len(scan)):
        if role[i] == "out":
            continue
        c = col(lv[i]); ls = "-"
        ax1.plot(q, d["ssnr_mix"][i], color=c, lw=1.0, alpha=0.75, ls=ls)
        ax2.plot(q, d["dcoh"][i], color=c, lw=1.0, alpha=0.75, ls=ls)
        ax3.plot(q, dqe_mix[i], color=c, lw=1.0, alpha=0.75, ls=ls)
    jo = np.where(role == "out")[0]
    if len(jo):                                   # one curve: mean over the device-retracted ends of this area
        lab = "device retracted (mixed, mean of ends)"
        ax1.plot(q, d["ssnr_mix"][jo].mean(0), color="0.2", lw=1.3, ls=(0, (1, 1)), label=lab)
        ax2.plot(q, d["dcoh"][jo].mean(0), color="0.2", lw=1.3, ls=(0, (1, 1)), label=lab)
        ax3.plot(q, dqe_mix[jo].mean(0), color="0.2", lw=1.3, ls=(0, (1, 1)), label=lab)
    lbl_best = rf"coherent mode 0, $\langle\ell\rangle = {l_m[ib]:+.1f}$ ({sV[ib]:+.1f} V)"   # no scan numbers in the paper
    REF = [("ssnr_ideal", "k", "--", "ideal round aperture (pure)"),
           ("ssnr_defocus", "tab:orange", "-.", r"defocused aperture ($\Delta f = 2\,\mathrm{DOF}$)"),
           ("ssnr_holo", "tab:purple", ":", "STEM holography (twin probes, $d = 10$ nm)")]
    ax1.plot(q, best_coh, color="tab:green", lw=2, label=lbl_best)
    ax3.plot(q, best_coh ** 2 / 4, color="tab:green", lw=2, label=lbl_best)
    for k, c, ls, lab in REF:
        ax1.plot(q, d[k], color=c, ls=ls, lw=2, label=lab)
        ax3.plot(q, d[k] ** 2 / 4, color=c, ls=ls, lw=2, label=lab)
    ax3.axhline(0.5, color="gray", ls="-.", lw=1, label="iterative-ptychography bound")
    for ax, yl in ((ax1, "dose-normalized SSNR$(q)$"), (ax2, r"$D_\mathrm{coh}(q) = L_\rho / L_\mathrm{up}$"),
                   (ax3, r"$\mathrm{DQE}_\rho(q) = \mathrm{SSNR}_\rho^2 / 4$")):
        ax.axvline(1.0, color="gray", ls=":", lw=1); ax.set_xlim(0, QMAX)
        ax.set_xlabel(r"$q / q_\mathrm{probe}$"); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    ax2.set_ylim(0, 1.02)
    # thin coloured lines = measured mixed states (reconstructions), one per scan end; say so in the legend
    meas = _L2D([], [], color=cmap(0.85), lw=1.0, alpha=0.75,
                  label=r"measured, device inserted (colour: $\langle\ell\rangle$)")
    for ax in (ax1, ax2, ax3):
        h, lb = ax.get_legend_handles_labels()
        ax.legend(handles=[meas] + h, loc="upper right", fontsize=8.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=[ax2, ax4], label=r"measured mean OAM $\langle\ell\rangle$", fraction=0.08)
    for lab, ax in zip("abcd", (ax1, ax2, ax3, ax4)):
        panel_label(ax, lab)

    for k in range(len(us)):
        mk = "o" if sarea[k] == 2 else "s"
        xe = np.ptp(l_e[k]) / 2
        mf = "white" if srole[k] == "out" else "C0"
        ax4.errorbar(l_m[k], Em[k], xerr=xe, yerr=np.ptp(Em_e[k]) / 2, fmt=mk, color="C0", mfc=mf, capsize=2, ms=6)
        ax4.errorbar(l_m[k], Ec[k], xerr=xe, yerr=np.ptp(Ec_e[k]) / 2, fmt=mk, color="C2", mfc="white", capsize=2, ms=6)
    ax4.axhline(E_ideal, color="k", ls="--", lw=1.5)
    ax4.axhline(E_def, color="tab:orange", ls="-.", lw=1.5)
    ax4.axhline(E_holo, color="tab:purple", ls=":", lw=1.5)
    if z is not None:
        ax4.plot(d["l"], [eff(x) for x in z["ssnr_shadow_l"]], "x", color="0.3", ms=6, mew=1.2)
    from matplotlib.lines import Line2D
    ax4.legend(handles=[Line2D([], [], marker="o", color="C0", ls="", label="mixed state (delivered)"),
                        Line2D([], [], marker="o", color="C2", mfc="white", ls="", label="coherent (mode 0 only)"),
                        Line2D([], [], marker="o", color="C0", mfc="white", ls="", label="device retracted (mixed)"),
                        Line2D([], [], color="k", ls="--", label="ideal round aperture"),
                        Line2D([], [], color="tab:orange", ls="-.", label=r"defocused ($\Delta f = 2\,\mathrm{DOF}$)"),
                        Line2D([], [], color="tab:purple", ls=":", label="STEM holography"),
                        Line2D([], [], color="0.3", marker="x", ls="", label="pure vortex, measured support")],
               fontsize=7, loc="upper right", ncol=2, framealpha=0.9, columnspacing=0.8, handlelength=1.6)
    ax4.set_xlabel(r"measured mean OAM $\langle\ell\rangle$")
    ax4.set_ylabel(r"dose efficiency $\int \mathrm{DQE}\,\mathrm{d}^2q$")
    ax4.set_ylim(0, 1.62 * ax4.get_ylim()[1]); ax4.grid(alpha=0.3)   # headroom: the legend sits above the data

    N_mix = nres(dqe_mix); N_floor = SNR0 ** 2 / (4 * PHI0 ** 2)
    for i in range(len(scan)):
        if role[i] != "out":
            ax5.plot(q, N_mix[i], color=col(lv[i]), lw=0.9, alpha=0.45)
    ax5.plot(q, N_best, color="tab:red", lw=2.2, label=rf"delivered vortex, $\langle\ell\rangle = {l_m[ib]:+.1f}$ (mixed)")
    ax5.plot(q, nres(best_coh ** 2 / 4), color="tab:green", lw=2, label=lbl_best)
    for k, c, ls, lab in REF:
        ax5.plot(q, nres(d[k] ** 2 / 4), color=c, ls=ls, lw=2, label=lab)
    ax5.plot(q, nres(d["ssnr_mix"][jo].mean(0) ** 2 / 4), color="0.2", lw=1.5, ls=(0, (1, 1)),
             label="device retracted (mixed, mean)")
    ax5.axhline(N_floor, color="gray", lw=1, label=f"ideal-Zernike floor ({N_floor:.0f} $e^-$/resel)")
    ax5.axvline(1.0, color="gray", ls=":", lw=1)
    ax5.set_yscale("log"); ax5.set_xlim(0, QMAX); ax5.set_ylim(N_floor * 0.6, 1e6)
    ax5.set_xlabel(r"$q / q_\mathrm{probe}$")
    ax5.set_ylabel("dose to reach SNR$_0 = 5$\n($e^-$ / resolution element)")
    panel_label(ax5, "e")
    ax5.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5, frameon=False)
    ax5.grid(alpha=0.3, which="both")
    txt = (f"$\\phi_0 = {PHI0}$ rad, SNR$_0 = 5$ (Rose); dose $\\propto 1/\\phi_0^2$\n"
           f"fluence $D = N\\,(2q)^2$, delivered vortex vs round aperture:")
    for x in (0.1, 0.8):
        txt += (f"\n  $q = {x}\\,q_\\mathrm{{probe}}$ ({1 / (x * NA.Q_PROBE):.0f}$\\,\\mathrm{{\\AA}}$): "
                f"{fl(N_best, x):.1f} vs {fl(N_ideal, x):.1f}$\\,e^-/\\mathrm{{\\AA}}^2$")
    ax5.text(0.985, 0.03, txt, transform=ax5.transAxes, fontsize=8.5, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7", alpha=0.9))
    savefig(fig, f"fig_ssnr_native{SUF}.png", pdf=True)


if __name__ == "__main__":
    main()
