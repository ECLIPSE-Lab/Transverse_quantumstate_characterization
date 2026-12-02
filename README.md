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

Outputs go to `typst/figures/` (figures) and `typst/figures/data/` (tables, numbers). `typst/figures/fig1_setup/`
holds the rendered sketch and textures of Fig. 1a.

## Inputs

Set these environment variables:

- `NPZ`: folder with the reconstructions `fast_<scan>_accurate_<run><end>.npz` (Zenodo deposit).
- `CACHE_DIR`: folder for the sorter cache that `fig_oam_sorter_native.py` writes and `movie_rho_native.py` reads.
- `SWEEP_DIR`: the acquisition folder of the purity series (for Fig. 1 only).
- `AREA`: specimen area, 2 (main text, default) or 3 (Supplementary Information).

Example:

    cd scripts
    NPZ=/path/to/reconstructions CUDA_VISIBLE_DEVICES="" AREA=2 python fig_mode_powers_native.py

## Requirements

Python 3.12 with the packages in `requirements.txt`, and scatterem (https://github.com/scatterem/scatterem).
The sorter uses `scatterem.diagnostics.metrics` (`oam_spectrum`, `oam_density_matrix`, `to_aperture_plane`,
`remove_translation_gauge`). Fig. 1a needs Blender (`bpy`) and ffmpeg for the movie.

## Licence

MIT, see `LICENSE`. The scatterem package that the scripts use has its own licence (Apache-2.0).
