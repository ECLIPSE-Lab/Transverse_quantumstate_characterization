# Transverse quantum-state characterization of programmable electron optics

Analysis and figure scripts for the paper *Transverse quantum-state characterization of programmable electron
optics* (S. You, P. Rosi, E. Rotunno, A. Roncaglia, L. Belsito, A. H. Tavabi, R. E. Dunin-Borkowski, V. Grillo,
P. M. Pelz).

The scripts read the mixed-state ptychographic reconstructions of the purity series (native detector sampling,
two reconstructions per scan, "ends" a and b) and make the figures, tables and numbers of the main text and the
Supplementary Information. The reconstructions and the raw 4D-STEM data are deposited on Zenodo (DOIs in the
paper). The reconstruction itself is part of the scatterem package.

## Contents

| Script | Output |
| --- | --- |
| `native_set.py` | loads the reconstructions; the virtual OAM sorter of the paper (`oam`, `oam_rho`) |
| `native_analysis.py` | coherence envelopes and SSNR of the reconstructed modes |
| `fig1_setup_assets_native.py`, `fig1_setup_blender.py`, `fig1_combined.py` | Fig. 1 (Blender sketch and probe states) |
| `fig_objects_native.py` | Fig. 2 and Supplementary Fig. S3 (object phase) |
| `fig_mode_powers_native.py` | Fig. 3, Supplementary Figs. S4 and S8 (mode powers) |
| `fig_oam_sorter_native.py`, `oam_centre.py` | Fig. 4 and Supplementary Fig. S5 (OAM sorting, sorting-axis checks) |
| `fig_coherence_native.py` | Supplementary Fig. S6 (coherence envelopes) |
| `fig_ssnr_native.py` | Fig. 5 and Supplementary Fig. S7 (dose efficiency) |
| `fig_purity_z42.py`, `table_purity_z42.py` | Supplementary Fig. S9 and Table S3 (purity with bounds) |
| `fig_probe_native.py` | Supplementary Figs. S1 and S2 (mode galleries) |
| `movie_rho_native.py` | Supplementary Movie 1 (OAM density matrices) |
| `oam_astig_check.py` | check of the astigmatism removal before the sorting |
| `common.py`, `fig_frft_propagation.py` | shared helpers |
| `link_deposit.py` | links the reconstructions of the Zenodo deposit to the file names of `native_set.py` |

Outputs go to `typst/figures/` (figures) and `typst/figures/data/` (tables, numbers). `typst/figures/fig1_setup/`
holds the rendered sketch and textures of Fig. 1a.

## Inputs

Set these environment variables:

- `NPZ`: folder with the reconstructions `fast_<scan>_accurate_<run><end>.npz` (Zenodo deposit, linked with
  `link_deposit.py`; see "Demo").
- `CACHE_DIR`: folder for the sorter cache that `fig_oam_sorter_native.py` writes and `movie_rho_native.py` reads.
- `SWEEP_DIR`: the acquisition folder of the purity series (for Fig. 1 only).
- `AREA`: specimen area, 2 (main text, default) or 3 (Supplementary Information).

Example:

    cd scripts
    NPZ=/path/to/reconstructions CUDA_VISIBLE_DEVICES="" AREA=2 python fig_mode_powers_native.py

## System requirements

- Operating system: tested on Linux (Ubuntu 24.04). The scripts use only Python packages and should also run on
  macOS and Windows; these were not tested.
- Python 3.12 with the packages in `requirements.txt` (tested with numpy 2.5, scipy 1.18, PyTorch 2.11) and
  scatterem 0.5.1 (https://doi.org/10.5281/zenodo.24728946, also on PyPI).
- The sorter uses `scatterem.diagnostics.metrics` (`oam_spectrum`, `oam_density_matrix`, `to_aperture_plane`,
  `remove_translation_gauge`).
- No special hardware: the scripts run on a CPU and need about 2 GB of memory. Fig. 1a needs Blender (`bpy`), and
  the movie needs ffmpeg.
- The reconstruction itself (scatterem, not part of this repository) needs an NVIDIA GPU; see "Demo".

## Installation

    python3.12 -m venv venv
    source venv/bin/activate
    pip install scatterem==0.5.1 -r requirements.txt

The installation took 2 minutes on a desktop computer with a fast network connection (6 GB, most of it PyTorch
with CUDA). It takes longer on a slower connection.

## Demo

1. Download `purity_series_reconstructions.zip` (0.6 GB) and `purity_series_scans.csv` from the Zenodo record
   https://doi.org/10.5281/zenodo.24444109, unpack the zip, and link the files to the names that the scripts read:

       python scripts/link_deposit.py /path/to/unpacked_zip purity_series_scans.csv /path/to/npz

2. Run one script:

       cd scripts
       NPZ=/path/to/npz CUDA_VISIBLE_DEVICES="" AREA=2 python fig_mode_powers_native.py

3. Expected output: `typst/figures/fig_mode_powers_native.png` and `.pdf`, the same as Fig. 3 of the paper. The
   run takes about 30 s on one CPU of a desktop computer.

A worked example of the reconstruction itself, from the raw data of one scan (+1.0 V) to the purity, the OAM
spectrum and the OAM density matrix, is the marimo notebook `notebooks/mems_vortex_scan1074.py` of scatterem 0.5.1.
It downloads the data (4.7 GB) and runs in a web browser on molab
(https://molab.marimo.io/github/scatterem/scatterem/blob/v0.5.1/notebooks/mems_vortex_scan1074.py), or locally
with `marimo edit`. It needs an NVIDIA GPU with about 40 GB of memory; with the default settings it took 30 minutes
on an RTX A6000. The notebook gives the expected results and explains why its central crop gives a higher purity
than the full scan.

## Instructions for use and reproduction

Each script in the table under "Contents" makes the named figure, table or numbers from the reconstructions; set
the variables under "Inputs" and run the script as in the demo. Running the scripts with `AREA=2` and `AREA=3`
reproduces the figures, tables and numbers listed under "Contents". The manifest of the Zenodo
record gives the reconstruction command of each scan, to reproduce the reconstructions from the raw data with
scatterem 0.5.1.

## Licence

MIT, see `LICENSE`. The scatterem package that the scripts use has its own licence (Apache-2.0).
