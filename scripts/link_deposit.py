"""Link the reconstructions of the Zenodo deposit to the file names that native_set.py reads.

Usage:
    python link_deposit.py <unpacked purity_series_reconstructions> <purity_series_scans.csv> <NPZ folder>

Both input files are in Zenodo record 10.5281/zenodo.24444109. The script makes, for every scan and end,
a symbolic link <NPZ>/fast_<scan>_accurate_<run_tag><end>.npz to the deposit file (and the run .json beside
it). Then set NPZ=<NPZ folder> for the scripts.
"""
import csv
import os
import sys

src, table, dst = (os.path.abspath(a) for a in sys.argv[1:4])
os.makedirs(dst, exist_ok=True)
n = 0
with open(table, newline="") as f:
    for row in csv.DictReader(f):
        for end in "ab":
            rel = row[f"recon_end_{end}"]
            if not rel:
                continue
            for ext in (".npz", ".json"):
                target = os.path.join(src, os.path.splitext(rel)[0] + ext)
                if not os.path.exists(target):
                    continue
                link = os.path.join(dst, f"fast_{row['scan']}_accurate_{row['run_tag']}{end}{ext}")
                if os.path.lexists(link):
                    os.remove(link)
                os.symlink(target, link)
                n += ext == ".npz"
print(f"linked {n} reconstructions into {dst}")
