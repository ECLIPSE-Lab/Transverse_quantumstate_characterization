"""Supplementary Table S1: purity of every native scan, from fig_purity_z42.py outputs.

Reads typst/figures/data/purity_z42.csv (vortex scans) and typst/figures/purity_z42_numbers.json (0 V and device
retracted). Writes typst/figures/data/purity_z42_table.typ, which defines purity_rows for supplement.typ.

Run:  python table_purity_z42.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "typst", "figures")
rows = list(csv.DictReader(open(os.path.join(FIG, "data", "purity_z42.csv"))))
refs = json.load(open(os.path.join(FIG, "purity_z42_numbers.json")))["refs"]


def num(x, n=3):
    return "–" if x in ("", None) else f"{float(x):.{n}f}"


def sgn(x, n=1):
    v = float(x)
    return f"${'minus' if v < 0 else 'plus'} {abs(v):.{n}f}$" if round(v, n) != 0 else f"${0:.{n}f}$"


def status(r):
    if r["reportable"] == "True":
        return "reported"
    if r["demoted"]:
        return "no set within 3 ħ (corrected ⟨l⟩)"
    if r["set_ok"] != "True":
        return "no set within 3 ħ"
    if r["c_ends"] != "True":
        return f"ends differ by {abs(float(r['purity_a']) - float(r['purity_b'])):.2f}"
    return "conditions not met"


out = []
for r in sorted(rows, key=lambda r: (int(r["area"]), float(r["V"]))):
    bound = (f"{float(r['bound_lo']):.2f}–{float(r['bound_hi']):.2f}" if r["bound_lo"] else "–")
    out.append([r["scan"], r["area"], sgn(r["V"]), sgn(r["l_corr"]), num(r["purity_a"]), num(r["purity_b"]),
                num(r["purity_mean"]), bound, num(r["mapped"]), status(r)])
for r in sorted(refs, key=lambda r: (r["area"], r["kind"])):
    out.append([str(r["scan"]), str(r["area"]), "0.0" if r["kind"] == "0 V" else "out", sgn(r["l_corr"]),
                num(r["purity_a"]), num(r["purity_b"]), num(r["purity_mean"]), "–", "–",
                "0 V, no set" if r["kind"] == "0 V" else "device retracted, no set"])
cells = ",\n".join("  " + ", ".join(f"[{c}]" for c in row) for row in out)
open(os.path.join(FIG, "data", "purity_z42_table.typ"), "w").write("#let purity_rows = (\n" + cells + ",\n)\n")
print(len(out), "rows")

# Supplementary Table S2: the nine sets of simulated states (purity_z42_numbers.json, "sets")
A3 = {"CA", "CN3", "CF3"}                                  # fig_purity_z42.AREA3_SET
sets = json.load(open(os.path.join(FIG, "purity_z42_numbers.json")))["sets"]
srows = []
for n, s in sorted(sets.items(), key=lambda kv: (kv[0] in A3, kv[1]["l_mean"])):
    srows.append([n, "3" if n in A3 else "2", "1107" if n in A3 else "1085", sgn(s["l_mean"]),
                  "yes" if s["calibrated"] else "no", f"$minus {s['e_high']:.3f}$", f"$plus {s['e_low']:.3f}$",
                  f"{s['max_end_diff']:.3f}", " / ".join(f"{m:.3f}" for m in s["means"])])
cells = ",\n".join("  " + ", ".join(f"[{c}]" for c in row) for row in srows)
open(os.path.join(FIG, "data", "purity_z42_sets_table.typ"), "w").write("#let set_rows = (\n" + cells + ",\n)\n")
print(len(srows), "set rows")
