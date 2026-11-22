"""Purity at native sampling over the full voltage range: Z39 + Z40 + Z41 + control Z42 (JUPITER, 17-21 November 2026).

Z42 (CONTROLS.md, frozen 20 Nov 2026) adds two plant sets near -21 hbar: CF2 (area 2, src1085, charge shift -39, pids
990329-990332) and CF3 (area 3, src1107, shift -40, pids 990333-990336), run with tag z42. All rules as Z41; the area-3
own set is the nearest area-3 set within 3 hbar, and the margin set is the nearest area-3 set of the same sign.
Without Z42_DIR the script leaves CF2/CF3 out and reproduces the Z41 outputs (check).

Z41 adds the scans at negative voltage (area 2: 1073, 1078, 1081, 1075; area 3: 1112, 1103, 1111, 1116) and two plant
sets at negative OAM: CN2 (area 2, src1085, charge shift -32, pids 990321-990324) and CN3 (area 3, src1107, pids
990325-990328). Setting and rules as Z39/Z40 (recon_hse2/plant/CONTROLS.md: Z38 rules 1-4, Z40-A1, Z41 freeze):

  mirror rule   CN2 and CN3 each calibrated, and each level's mean of the ends within 0.02 of its positive twin
                (CN2 vs C0, CN3 vs CA): then CL, CM, CH also apply at -<l>. Otherwise only sets within 3 hbar of the
                negative <l> apply.
  applicability CN2 is an area-2 set (as C0); CN3 is the area-3 set (as CA). Area 3: CN3 within 3 hbar -> CN3 alone;
                otherwise a side set (area-2 set within 3 hbar) together with the margins of the area-3 set of the
                same sign of <l> (CA or CN3).

Outputs
  figures/data/purity_z41.csv          one row per measured scan with a voltage, with every condition
  figures/purity_z41_numbers.json      plant sets, mirror test, reportable values, references, trend
  figures/fig_purity_z41.png / .pdf    a: plant sets; b: purity against <l> over -25..25 hbar;
                                       c: purity at -V against +V (same area, same |V|)

Inputs (as fig_purity_z40.py, plus Z41_DIR)
  Z39_DIR, Z40_DIR, Z41_DIR  copies of the JUPITER folder mems_z38 with the json results (plants p9903xx, real/, logs/)
  Z35_JSON   JSON files of the 2 x 2 full run (tag z35a; 1085: z32da), for the line of condition 4
  SWEEP_DIR  session folder 2026-11-15_vortex (voltages)

Run:  Z39_DIR=... Z40_DIR=... Z41_DIR=... Z35_JSON=... SWEEP_DIR=... python fig_purity_z41.py
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "typst", "figures")
OUT = os.environ.get("OUT_TAG", "z42")
Z39, Z40, Z41, J35, SW = (os.environ[k] for k in ("Z39_DIR", "Z40_DIR", "Z41_DIR", "Z35_JSON", "SWEEP_DIR"))
Z42 = os.environ.get("Z42_DIR")
SETS = {"C0": range(990301, 990305), "CH": range(990305, 990309), "CL": range(990309, 990313),
        "CA": range(990313, 990317), "CM": range(990317, 990321),
        "CN2": range(990321, 990325), "CN3": range(990325, 990329)}
if Z42:
    SETS.update(CF2=range(990329, 990333), CF3=range(990333, 990337))
RUNDIR = {"CM": ("z40", Z40), "CN2": ("z41", Z41), "CN3": ("z41", Z41), "CF2": ("z42", Z42), "CF3": ("z42", Z42)}
AREA3_SET = {"CA", "CN3", "CF3"}                       # sets made from an area-3 source
TWIN = {"CN2": "C0", "CN3": "CA"}
POS = [1072, 1074, 1082, 1085, 1105, 1106, 1107, 1110]
NEG = [1073, 1075, 1078, 1081, 1103, 1111, 1112, 1116]
REF = {1087: ("0 V", 2), 1118: ("0 V", 3), 1068: ("device retracted", 2), 1096: ("device retracted", 3)}


def jz(d, run, scan, end):
    f = glob.glob(os.path.join(d, "**", f"fast_{scan}_accurate_{run}{end}.json"), recursive=True)
    return json.load(open(f[0])) if f else None


def from_log(d, run, pid, end):
    """Last pass of an interrupted run (provisional value; plant 990319 of Z40)."""
    last = [ln for ln in open(os.path.join(d, "logs", f"recon_{pid}_{run}{end}.log")) if ln.startswith("pass ")][-1].split()
    return dict(purity=float(last[last.index("purity") + 1]), l_mean=float(last[last.index("<l>") + 1]),
                passes=int(last[1]) + 1, provisional=True)


def bound_of(rows):
    """Rule of Z33 over the ends of one plant set."""
    err = [r[e] - r["planted"] for r in rows for e in ("a", "b")]
    rec = [r[e] for r in rows for e in ("a", "b")]
    means = [0.5 * (r["a"] + r["b"]) for r in rows]
    return dict(plants=rows, e_high=max(0.0, max(err)), e_low=max(0.0, -min(err)), range=[min(rec), max(rec)],
                calibrated=all(abs(r["a"] - r["b"]) <= 0.03 for r in rows) and bool(np.all(np.diff(means) >= 0.03)),
                failed=any(abs(x) > 0.15 for x in err), l_mean=float(np.mean([r[k] for r in rows for k in ("la", "lb")])),
                means=means, max_end_diff=max(abs(r["a"] - r["b"]) for r in rows))


cal = {}
for name, pids in SETS.items():
    run, D = RUNDIR.get(name, ("z39", Z39))
    rows = []
    for pid in pids:
        a, b = (jz(D, run, pid, e) or from_log(D, run, pid, e) for e in "ab")
        pf = glob.glob(os.path.join(D, "plants", f"p{pid}", f"plant_{pid}.json"))
        rows.append(dict(pid=pid, planted=json.load(open(pf[0]))["planted_purity"], a=a["purity"], b=b["purity"],
                         la=a["l_mean"], lb=b["l_mean"], provisional=bool(a.get("provisional") or b.get("provisional")),
                         passes=[a.get("passes", 150), b.get("passes", 150)]))
    rows.sort(key=lambda r: r["planted"])
    cal[name] = bound_of(rows)

# ---------------------------------------------------------------- mirror rule (Z41, frozen 13:15 CET)
mirror = {}
for n, t in TWIN.items():
    d = [abs(x - y) for x, y in zip(cal[n]["means"], cal[t]["means"])]
    mirror[n] = dict(twin=t, calibrated=cal[n]["calibrated"], level_diff=d, within=all(x <= 0.02 for x in d))
mirror_holds = all(m["calibrated"] and m["within"] for m in mirror.values())

# voltages, 2 x 2 line (condition 4)
info = {}
for blk, d in ((1, "E_sweeps"), (2, "E_sweeps_block2")):
    for r in csv.DictReader(open(os.path.join(SW, d, "sweep_log.csv"))):
        info[int(r["scan"])] = (blk, float(r["V"]))
line = {}
for blk in (1, 2):
    pts = []
    for s, (b, V) in info.items():
        f = os.path.join(J35, f"fast_{s}_accurate_{'z32da' if s == 1085 else 'z35a'}.json")
        if b == blk and os.path.exists(f):
            pts.append((V, json.load(open(f))["l_mean"]))
    x, y = np.array(pts).T
    g, o = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
    line[blk] = (float(g), float(o))


def set_l(n, L):
    """<l> of set n as seen from a scan at <l> = L (positive side sets mirrored when the mirror rule holds)."""
    l0 = cal[n]["l_mean"]
    if mirror_holds and n in ("CH", "CL", "CM") and L < 0:
        return -l0
    return l0


def applicable(area, L):
    near = [n for n in cal if abs(L - set_l(n, L)) <= 3.0]
    if area == 2:
        return [n for n in near if n not in AREA3_SET]
    own = sorted([n for n in near if n in AREA3_SET], key=lambda n: abs(L - set_l(n, L)))
    if own:
        return own[:1]
    side = [n for n in near if n in ("CH", "CL", "CM", "CN2", "CF2")]
    same = [n for n in AREA3_SET if n in cal and np.sign(cal[n]["l_mean"]) == np.sign(L)]
    margin = min(same, key=lambda n: abs(L - cal[n]["l_mean"])) if same else ("CN3" if L < 0 else "CA")
    return side + ([margin] if side else [])


# Scans that pass the frozen rule with the production <l> but not with the corrected sorter (decision 21 Nov 2026):
# the paper quotes corrected <l>, and these scans are shown as output only.
LCORR = {}                                             # corrected-sorter <l>, mean of the ends (fig_oam_sorter_native.py)
for _suf in ("", "_area3"):
    for _r in csv.DictReader(open(os.path.join(HERE, "..", "typst", "figures", "data", f"oam_sorter_native{_suf}.csv"))):
        LCORR.setdefault(int(_r["scan"]), []).append(float(_r["mean_l"]))
LCORR = {k: float(np.mean(v)) for k, v in LCORR.items()}
# Paper decision after the frozen rule (CONTROLS.md, 21 Nov 2026): a frozen-reportable scan whose corrected-sorter <l>
# lies more than 3 hbar from every set it was assigned loses its bound (1116 on 21 Nov).


def run_of(s):
    return ("z41", Z41) if s in NEG else ("z39", Z39)


rows = []
for s in POS + NEG:
    blk, V = info[s]; area = 2 if blk == 1 else 3
    run, D = run_of(s)
    a, b = jz(D, run, s, "a"), jz(D, run, s, "b")
    L = 0.5 * (a["l_mean"] + b["l_mean"]); m = 0.5 * (a["purity"] + b["purity"])
    sets = applicable(area, L)
    r = dict(scan=s, area=area, V=V, run=run, purity_a=a["purity"], purity_b=b["purity"], purity_mean=m, l_a=a["l_mean"],
             l_b=b["l_mean"], l_mean2=L, l_corr=LCORR[s], sets="+".join(sets))
    r["set_ok"] = bool(sets) and not any(cal[n]["failed"] for n in sets)
    r["c_ends"] = abs(a["purity"] - b["purity"]) <= 0.03 and abs(a["l_mean"] - b["l_mean"]) <= 2.0
    lo = max([cal[n]["range"][0] for n in sets], default=np.nan); hi = min([cal[n]["range"][1] for n in sets], default=np.nan)
    r["c_range"] = bool(sets) and lo <= m <= hi
    g, o = line[blk]; r["c_line"] = abs(L - (g * V + o)) <= 3.0
    r["reportable"] = bool(r["set_ok"] and r["c_ends"] and r["c_range"] and r["c_line"])
    if r["reportable"]:
        eh = max(cal[n]["e_high"] for n in sets); el = max(cal[n]["e_low"] for n in sets)
        r["bound_lo"], r["bound_hi"] = m - eh, m + el
        r["mapped"] = (float(np.interp(m, cal[sets[0]]["means"], [p["planted"] for p in cal[sets[0]]["plants"]]))
                       if len(sets) == 1 and cal[sets[0]]["calibrated"] and cal[sets[0]]["means"][0] <= m <= cal[sets[0]]["means"][-1]
                       else None)
    else:
        r["bound_lo"] = r["bound_hi"] = r["mapped"] = None
    r["reportable_frozen"] = r["reportable"]; r["demoted"] = ""
    far = {n: abs(LCORR[s] - cal[n]["l_mean"]) for n in (r["sets"].split("+") if r["sets"] else []) if n in cal}
    if r["reportable"] and far and min(far.values()) > 3.0:
        r["reportable"] = False
        r["demoted"] = f"corrected <l> {LCORR[s]:+.1f} hbar lies " + " and ".join(f"{v:.1f} hbar from {n}" for n, v in far.items())
        r["bound_lo"] = r["bound_hi"] = r["mapped"] = None
    rows.append(r)

refs = []
for s, (kind, area) in REF.items():
    a, b = jz(Z40, "z40", s, "a"), jz(Z40, "z40", s, "b")
    refs.append(dict(scan=s, kind=kind, area=area, purity_a=a["purity"], purity_b=b["purity"],
                     purity_mean=0.5 * (a["purity"] + b["purity"]), l_a=a["l_mean"], l_b=b["l_mean"],
                     l_mean2=0.5 * (a["l_mean"] + b["l_mean"]), l_corr=LCORR[s], end_diff=abs(a["purity"] - b["purity"])))

trend = {}
for area in (2, 3):
    pts = [(r["l_mean2"], r["purity_mean"]) for r in rows if r["area"] == area and r["reportable"]]
    rho = None
    if len(pts) >= 4:
        x, y = np.array(pts).T; rho = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
    trend[area] = dict(n=len(pts), rho=rho)
trend_stated = all(trend[a]["rho"] is not None and abs(trend[a]["rho"]) >= 0.6 for a in (2, 3)) and \
    np.sign(trend[2]["rho"] or 0) == np.sign(trend[3]["rho"] or 0)

pairs = []                                     # same area, same |V|
for r in rows:
    if r["V"] < 0:
        t = [q for q in rows if q["area"] == r["area"] and abs(q["V"] + r["V"]) < 1e-6]
        if t:
            pairs.append(dict(area=r["area"], V=-r["V"], neg=r["scan"], pos=t[0]["scan"], p_neg=r["purity_mean"],
                              p_pos=t[0]["purity_mean"], l_neg=r["l_mean2"], l_pos=t[0]["l_mean2"],
                              ends_neg=r["c_ends"], ends_pos=t[0]["c_ends"]))

os.makedirs(os.path.join(FIG, "data"), exist_ok=True)
with open(os.path.join(FIG, "data", f"purity_{OUT}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
numbers = dict(sets=cal, mirror=mirror, mirror_holds=bool(mirror_holds), line_2x2=line, scans=rows, refs=refs,
               trend=trend, trend_stated=bool(trend_stated), pairs=pairs)
json.dump(numbers, open(os.path.join(FIG, f"purity_{OUT}_numbers.json"), "w"), indent=1, default=float)

# ---------------------------------------------------------------- figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CS = {"C0": "#1b6ca8", "CH": "#7a3e9d", "CL": "#2a9d55", "CM": "#b8860b", "CA": "#c05a00", "CN2": "#4fa3d9", "CN3": "#e08a3c", "CF2": "#0b3d66", "CF3": "#8a3b00"}
LAB = {n: ("area 3" if n in AREA3_SET else "area 2") + r", $\langle l\rangle\approx$" + f"{cal[n]['l_mean']:.0f}" for n in cal}
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), constrained_layout=True)
ax[0].plot([0, 0.6], [0, 0.6], "-", lw=0.8, color="0.5")
for n, c in cal.items():
    p = [r["planted"] for r in c["plants"]]
    ax[0].plot(p, [r["a"] for r in c["plants"]], "o", ms=3.5, color=CS[n], label=LAB[n])
    ax[0].plot(p, [r["b"] for r in c["plants"]], "s", ms=3.5, mfc="none", color=CS[n])
ax[0].set_xlim(0, 0.55); ax[0].set_ylim(0, 0.55); ax[0].legend(fontsize=5.5, frameon=False, loc="upper left")
ax[0].set_xlabel("purity of the simulated state"); ax[0].set_ylabel("reconstructed purity (o end a, s end b)")
C = {2: "#1b6ca8", 3: "#c05a00"}
for area in (2, 3):
    rep = [r for r in rows if r["area"] == area and r["reportable"]]; oth = [r for r in rows if r["area"] == area and not r["reportable"]]
    for r in oth:
        ax[1].plot([r["l_corr"]] * 2, [r["purity_a"], r["purity_b"]], "-", lw=0.6, color=C[area], alpha=0.6)
    if oth:
        ax[1].plot([r["l_corr"] for r in oth], [r["purity_mean"] for r in oth], "o", mfc="none", ms=4, color=C[area],
                   label=f"area {area}, no bound")
    if rep:
        x = np.array([r["l_corr"] for r in rep]); y = np.array([r["purity_mean"] for r in rep])
        ax[1].errorbar(x, y, yerr=[y - np.array([r["bound_lo"] for r in rep]), np.array([r["bound_hi"] for r in rep]) - y],
                       fmt="o", ms=5, color=C[area], capsize=2, label=f"area {area}, reportable")
MK = {"0 V": "D", "device retracted": "^"}
for k in MK:
    for area in (2, 3):
        rr = [r for r in refs if r["kind"] == k and r["area"] == area]
        for r in rr:
            ax[1].plot([r["l_corr"]] * 2, [r["purity_a"], r["purity_b"]], "-", lw=0.6, color=C[area])
        ax[1].plot([r["l_corr"] for r in rr], [r["purity_mean"] for r in rr], MK[k], ms=4, mfc="none", color=C[area],
                   label=f"area {area}, {k} (no bound)")
ax[1].axvline(0, lw=0.5, color="0.7")
ax[1].set_xlim(-28, 28); ax[1].set_ylim(0, 0.5); ax[1].legend(fontsize=5, frameon=False, loc="upper left", ncol=2)
ax[1].set_xlabel(r"mean OAM $\langle l\rangle$ ($\hbar$)"); ax[1].set_ylabel(r"purity Tr $\rho^2$ (mean of the ends)")
for p in pairs:
    mk = "o" if (p["ends_neg"] and p["ends_pos"]) else "x"
    ax[2].plot(p["p_pos"], p["p_neg"], mk, ms=5, color=C[p["area"]])
    ax[2].annotate(f"{p['V']:.1f} V", (p["p_pos"], p["p_neg"]), fontsize=5, color=C[p["area"]],
                   xytext={(2, 1.0): (-24, -1), (3, 1.0): (-24, -5), (3, 0.8): (4, -7)}.get((p["area"], round(p["V"], 1)), (4, 2)),
                   textcoords="offset points")
ax[2].plot([0, 0.5], [0, 0.5], "-", lw=0.8, color="0.5"); ax[2].set_xlim(0.14, 0.26); ax[2].set_ylim(0.14, 0.26)
ax[2].set_xlabel(r"purity at $+V$"); ax[2].set_ylabel(r"purity at $-V$ (x: ends differ)")
for a_, l_ in zip(ax, "abc"):
    a_.text(-0.2, 1.02, l_, transform=a_.transAxes, fontsize=11, fontweight="bold")
fig.savefig(os.path.join(FIG, f"fig_purity_{OUT}.png"), dpi=300); fig.savefig(os.path.join(FIG, f"fig_purity_{OUT}.pdf"))

for n, c in cal.items():
    print(f"{n}: <l> {c['l_mean']:.1f}, plants", [(round(r['planted'], 2), round(r['a'], 3), round(r['b'], 3)) for r in c["plants"]],
          f"bound [rec - {c['e_high']:.3f}, rec + {c['e_low']:.3f}], range {c['range'][0]:.3f}-{c['range'][1]:.3f}, "
          f"calibrated {c['calibrated']}, failed {c['failed']}, max end diff {c['max_end_diff']:.3f}")
for n, m in mirror.items():
    print(f"mirror {n} vs {m['twin']}: calibrated {m['calibrated']}, level diffs {[round(x, 3) for x in m['level_diff']]}, within {m['within']}")
print("mirror rule holds:", mirror_holds)
for r in rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print("trend", trend, "stated", trend_stated)
for p in pairs:
    print("pair", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()})
