"""Mode powers and mixedness of the native-sampling reconstructions (revised data set of 15 November 2026).

Replaces fig_mode_powers.py (first data set). The only input is native_set.py. The script uses every scan that
native_set.available() returns, so the negative-voltage scans (z41) enter when their npz files exist.

Per scan and end (a: one-mode start, b: direct nine-mode start) the script computes
  <l>       mean OAM of the physical modes, from the default sorter of native_set.oam (|l| <= 120, 4x interpolation)
  p_m       fractional powers of the 8 orthonormalised physical modes (sum 1), p0 = largest
  purity    Tr rho^2 = sum p_m^2
  S         von Neumann entropy -sum p_m ln p_m (nats), and exp(S), the effective number of modes
The value of a scan is the mean of its two ends; the figure shows both ends.

Purity bounds and the reporting decision come from the outputs of fig_purity_z41.py
(figures/purity_z42_numbers.json). This script does not compute bounds. A scan without a row in that file is
reconstruction output with no bound.

AREA (env, default 2) selects the specimen area. AREA=2 writes the main-text files below. Another area writes the
same files with the suffix _area<AREA> (supplementary figure).

Outputs
  figures/fig_mode_powers_native.png (300 dpi) and .pdf
    a: stacked p_m per scan, ordered by <l>, references marked; one end per scan, the end that came closer to the
       known purity in the scan's own set of simulated states (chosen_ends; end a without an applicable set)
  figures/fig_mode_powers_ends.png / .pdf: panel a with both ends side by side (Supplementary Fig. S12)
    b: purity, p0 (left axis) and S (right axis) against <l>; bound of reportable purity values as bars
  figures/mode_powers_native_numbers.json
  figures/data/mode_powers_native.csv

Run:  CUDA_VISIBLE_DEVICES="" AREA=2 python fig_mode_powers_native.py      (env of native_set.py: NPZ, CODE)
"""
from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import native_set as ns

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "typst", "figures")
PURITY_JSON = os.path.join(FIG, "purity_z42_numbers.json")
ENDS = "ab"
AREA = int(os.environ.get("AREA", "2"))
SUF = "" if AREA == 2 else f"_area{AREA}"
AREA_MARK = {2: "o", 3: "s"}
QCOL = {"purity": "#0072B2", "p0": "#D55E00", "S": "#009E73"}       # Okabe-Ito, colour-vision safe
REF_TXT = {"zero": "0 V", "out": "retr."}


def entropy(p):
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


def bounds():
    """scan -> dict(reportable, lo, hi, source) from the fig_purity_z42.py outputs; missing file -> {}."""
    if not os.path.exists(PURITY_JSON):
        return {}, None
    d = json.load(open(PURITY_JSON))
    out = {}
    for r in d.get("scans", []):
        out[r["scan"]] = dict(reportable=bool(r["reportable"]), lo=r["bound_lo"], hi=r["bound_hi"],
                              purity_table=r["purity_mean"], status="reportable" if r["reportable"]
                              else "not reportable (conditions not met)")
    for r in d.get("refs", []):
        out[r["scan"]] = dict(reportable=False, lo=None, hi=None, purity_table=r["purity_mean"],
                              status="reconstruction output, no bound (reference)")
    return out, bool(d.get("trend_stated", False))


def chosen_ends():
    """scan -> (end, reason): the end that came closer to the known purity in the scan's own set(s) of simulated states.

    Per applicable set (purity_z42_numbers.json, 'sets' of the scan; none for a demoted scan), the level whose known
    purity is nearest the scan's measured purity decides; with two sets, the summed error decides. A scan without an
    applicable set (no set within 3 hbar, the 1116 demotion, the 0 V and device-retracted references) shows end a.
    """
    if not os.path.exists(PURITY_JSON):
        return {}
    d = json.load(open(PURITY_JSON)); sets = d["sets"]; out = {}
    for r in d["scans"]:
        names = [n for n in (r["sets"] or "").split("+") if n in sets]
        if not names or not r["set_ok"] or r["demoted"]:
            out[r["scan"]] = ("a", "no applicable set")
            continue
        err = {"a": 0.0, "b": 0.0}
        for n in names:
            pl = min(sets[n]["plants"], key=lambda q: abs(q["planted"] - r["purity_mean"]))
            for e in "ab":
                err[e] += abs(pl[e] - pl["planted"])
        e = min(err, key=err.get)
        out[r["scan"]] = (e, f"set {'+'.join(names)}: |end a - known| {err['a']:.3f}, |end b - known| {err['b']:.3f}")
    for r in d["refs"]:
        out[r["scan"]] = ("a", "reference, no set")
    return out


def measure():
    rows = []
    for s in [s for s in ns.available(ENDS) if ns.SCANS[s]["area"] == AREA]:
        for e in ENDS:
            d = ns.load(s, e)
            ls, pl = ns.oam(d["Q"])
            p = np.asarray(d["p"], float)
            S = entropy(p)
            rows.append(dict(scan=s, end=e, area=d["area"], V=d["V"], role=d["role"], l_mean=float((ls * pl).sum()),
                             p=p.tolist(), p0=float(p[0]), purity=float((p ** 2).sum()), S=S, expS=float(np.exp(S))))
            print(f"{s} {e} area {d['area']} V {d['V']} <l> {rows[-1]['l_mean']:+.2f} p0 {p[0]:.3f} "
                  f"purity {rows[-1]['purity']:.4f} S {S:.3f}", flush=True)
    return rows


def per_scan(rows, bnd):
    scans = []
    for s in dict.fromkeys(r["scan"] for r in rows):
        rr = {r["end"]: r for r in rows if r["scan"] == s}
        a, b = rr["a"], rr["b"]
        m = {k: 0.5 * (a[k] + b[k]) for k in ("l_mean", "p0", "purity", "S", "expS")}
        bd = bnd.get(s, dict(reportable=False, lo=None, hi=None, purity_table=None,
                             status="reconstruction output, no bound (no row in purity table)"))
        scans.append(dict(scan=s, area=a["area"], V=a["V"], role=a["role"], mean=m,
                          p_mean=(0.5 * (np.array(a["p"]) + np.array(b["p"]))).tolist(),
                          ends={e: {k: rr[e][k] for k in ("l_mean", "p", "p0", "purity", "S", "expS")} for e in ENDS},
                          end_diff={k: abs(a[k] - b[k]) for k in ("l_mean", "p0", "purity", "S", "expS")},
                          purity_status=bd["status"], reportable=bd["reportable"], bound=[bd["lo"], bd["hi"]],
                          purity_table=bd["purity_table"]))
    return scans


def mode_colours(n):
    try:
        from scatterem.vis import colormap_for_role
        cmap = colormap_for_role("intensity").cmap
        cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    except Exception:                                  # noqa: BLE001 -- fall back to a perceptual map
        cmap = plt.get_cmap("viridis")
    return [cmap(0.08 + 0.84 * k / (n - 1)) for k in range(n)]


def panel_a(ax, scans, pick=None):
    """Stacked p_m per scan; pick = {scan: end} shows one bar per scan, None shows both ends side by side."""
    n = len(scans[0]["p_mean"])
    col = mode_colours(n)
    x0, ticks, labels, w = 0.0, [], [], (0.38 if pick is None else 0.7)
    for area in sorted({s["area"] for s in scans}):
        grp = sorted([s for s in scans if s["area"] == area], key=lambda s: s["mean"]["l_mean"])
        start = x0
        for s in grp:
            show = ENDS if pick is None else pick.get(s["scan"], ("a",))[0]
            for j, e in enumerate(show):
                p = np.array(s["ends"][e]["p"]); bot = 0.0
                xc = x0 + ((j - 0.5) * (w + 0.02) if pick is None else 0.0)
                for k in range(n):
                    ax.bar(xc, p[k], w, bottom=bot, color=col[k], edgecolor="white", linewidth=0.3)
                    bot += p[k]
            if s["role"] != "vortex":
                ax.text(x0, 1.01, REF_TXT[s["role"]], ha="center", va="bottom", fontsize=7, rotation=90)
                ax.bar(x0, 1.0, (2 * w + 0.06) if pick is None else w + 0.06, fill=False, edgecolor="0.2", linewidth=0.8, linestyle="--")
            lm = s["mean"]["l_mean"]
            ticks.append(x0); labels.append(f"{'+' if lm >= 0.05 else '−' if lm <= -0.05 else ''}{abs(lm):.1f}")
            x0 += 1.0
        x0 += 0.7
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=7, rotation=90)
    ax.set_xlim(-0.7, x0 - 0.7 - 0.3)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("fractional mode power $p_m$")
    ax.set_xlabel(r"mean OAM $\langle l\rangle$ ($\hbar$)")
    h = [Patch(color=col[k], label=f"$m={k}$") for k in range(n)]
    ax.legend(handles=h, fontsize=6, ncol=4, loc="lower center", frameon=True, framealpha=0.9, edgecolor="none",
              handlelength=1.0, handletextpad=0.4, columnspacing=0.8, borderpad=0.3)   # inside, at the bottom (as the preprint)
    if pick is None:                               # main figure: no header (the caption says which end is shown)
        ax.text(0.0, 1.10, "left bar: end a, right bar: end b", transform=ax.transAxes, fontsize=7, va="bottom")


def panel_b(ax, scans):
    axS = ax.twinx()
    for s in scans:
        mk = AREA_MARK.get(s["area"], "^")
        la, lb = s["ends"]["a"]["l_mean"], s["ends"]["b"]["l_mean"]
        x = s["mean"]["l_mean"]
        for q, axx in (("purity", ax), ("S", axS)):
            ya, yb = s["ends"]["a"][q], s["ends"]["b"][q]
            y = s["mean"][q]
            c = QCOL[q]
            filled = s["reportable"] if q == "purity" else True
            if q == "purity" and s["reportable"]:
                lo, hi = s["bound"]
                axx.add_patch(plt.Rectangle((x - 0.45, lo), 0.9, hi - lo, color=c, alpha=0.18, lw=0, zorder=1))
            axx.errorbar(x, y, xerr=[[x - min(la, lb)], [max(la, lb) - x]], yerr=[[y - min(ya, yb)], [max(ya, yb) - y]],
                         fmt=mk, ms=5, color=c, mfc=c if filled else "white", mec=c, mew=1.0, elinewidth=0.9,
                         capsize=1.5, zorder=3)
    ax.set_xlabel(r"mean OAM $\langle l\rangle$ ($\hbar$)")
    ax.set_ylabel(r"purity $\mathrm{Tr}\,\rho^2$", color=QCOL["purity"])
    ax.tick_params(axis="y", colors=QCOL["purity"])
    axS.set_ylabel("entropy $S$ (nats)", color=QCOL["S"])
    axS.tick_params(axis="y", colors=QCOL["S"])
    ylo = min(min(s["ends"][e]["purity"] for e in ENDS) for s in scans)
    yhi = max(max(s["ends"][e]["purity"] for e in ENDS) for s in scans)
    lob = [s["bound"][0] for s in scans if s["reportable"]]
    ax.set_ylim(0, 1.05 * max(yhi, 0.3))
    if lob:
        ylo = min(ylo, min(lob))
    Smax = max(s["ends"][e]["S"] for s in scans for e in ENDS)
    axS.set_ylim(0, 1.05 * Smax)
    h = [Line2D([], [], color=QCOL["purity"], marker=AREA_MARK.get(AREA, "^"), ls="", label="purity"),
         Line2D([], [], color=QCOL["S"], marker=AREA_MARK.get(AREA, "^"), ls="", label="$S$ (right axis)"),
         Line2D([], [], color=QCOL["purity"], marker=AREA_MARK.get(AREA, "^"), mfc="white", ls="", label="purity, no bound"),
         Patch(color=QCOL["purity"], alpha=0.25, label="bound of purity")]
    ax.legend(handles=h, fontsize=6, ncol=2, loc="lower center", frameon=True, framealpha=0.9, edgecolor="none",
              handletextpad=0.4, columnspacing=0.8, borderpad=0.3, borderaxespad=0.15)   # inside, at the bottom edge
    return axS


def write(scans, trend_stated):
    os.makedirs(os.path.join(FIG, "data"), exist_ok=True)
    n = len(scans[0]["p_mean"])
    with open(os.path.join(FIG, "data", f"mode_powers_native{SUF}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "area", "V", "role", "end", "l_mean", *[f"p_m{k}" for k in range(n)], "p0", "purity", "S",
                    "expS", "reportable", "bound_lo", "bound_hi", "purity_status"])
        for s in scans:
            for e in (*ENDS, "mean"):
                v = s["mean"] if e == "mean" else s["ends"][e]
                p = s["p_mean"] if e == "mean" else v["p"]
                w.writerow([s["scan"], s["area"], s["V"], s["role"], e, v["l_mean"], *p, v["p0"], v["purity"], v["S"],
                            v["expS"], s["reportable"], s["bound"][0], s["bound"][1], s["purity_status"]])
    summ = {}
    for area in sorted({s["area"] for s in scans}):
        for kind, sel in (("vortex", lambda s: s["role"] == "vortex"), ("reference", lambda s: s["role"] != "vortex")):
            g = [s for s in scans if s["area"] == area and sel(s)]
            if g:
                summ[f"area{area}_{kind}"] = {k: [min(s["mean"][k] for s in g), max(s["mean"][k] for s in g)]
                                              for k in ("l_mean", "p0", "purity", "S", "expS")}
                summ[f"area{area}_{kind}"]["max_end_diff"] = {k: max(s["end_diff"][k] for s in g)
                                                             for k in ("l_mean", "p0", "purity", "S", "expS")}
    out = dict(area=AREA, source="native_set.py (native-sampling reconstructions, z39/z40/z41); bounds from purity_z42_numbers.json",
               ends=list(ENDS), trend_stated=trend_stated, linear_fits=False, summary=summ, scans=scans)
    json.dump(out, open(os.path.join(FIG, f"mode_powers_native_numbers{SUF}.json"), "w"), indent=1)


def main():
    bnd, trend_stated = bounds()
    rows = measure()
    scans = per_scan(rows, bnd)
    pick = chosen_ends()
    for sc in scans:
        sc["shown_end"], sc["shown_end_reason"] = pick.get(sc["scan"], ("a", "no row in purity table"))
        print("shown end", sc["scan"], sc["shown_end"], sc["shown_end_reason"])
    write(scans, trend_stated)
    # SI: both ends side by side (the two-start strategy)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    panel_a(ax, scans)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_mode_powers_ends{SUF}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[0.9, 1.0], wspace=0.3))
    panel_a(a1, scans, {sc["scan"]: sc["shown_end"] for sc in scans})
    panel_b(a2, scans)
    for ax, l in ((a1, "a"), (a2, "b")):
        ax.text(-0.16 if l == "a" else -0.22, 1.02, l, transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_mode_powers_native{SUF}.{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", os.path.join(FIG, f"fig_mode_powers_native{SUF}.png"))


if __name__ == "__main__":
    main()
