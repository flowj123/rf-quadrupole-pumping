# Measurement analysis

Notebooks that analyse **machine-development (MD) measurement data** from the AWAKE/SPS studies.
Unlike the rest of the repository (which simulates the manipulation), these process data recorded
on the real machines. They are kept here for reference and are independent of the BLonD simulation
pipeline.

## Notebooks

| Notebook | What it does |
|----------|--------------|
| `AWAKE_MD_analysis.ipynb` | Longitudinal **tomographic reconstruction** of AWAKE MD profiles. Reads measured bunch profiles (`.parquet`), applies cable / wall-current-monitor transfer-function corrections, reconstructs the phase space with `longitudinal_tomography`, and extracts emittance / matched-area / RMS parameters. |
| `SPS_MDscope_analysis.ipynb` | Analysis of SPS MD **oscilloscope** traces: builds waterfall plots of the bunch profile evolution, finds peaks, fits Gaussians, and applies the cable transfer-function correction (`apply_CTF`). |

## Dependencies

Install the analysis-only dependencies (kept separate from the simulation stack):

```bash
pip install -r analysis/requirements.txt
```

In addition to those PyPI packages, the notebooks import two **local modules that are not on PyPI
and not included in this repository** — put your copies on `PYTHONPATH`:

- **`plots`** — plotting helpers (`plots.mpl.uber_plot/uber_imshow/uber_bar`) and `plots/colormap.txt`.
  These are the predecessors of this repo's [`common/plotting`](../common/plotting/).
- **`my_scripts`** — `tomographics`, `plot_phase_space`, `transfer_function_correction`.

`blond_common` is vendored in this repository ([../blond_common](../blond_common/)). The **measurement
input data** (`.parquet` traces, `transfer_func/*.txt`, `results_2025/*/results.npz`) is not included
and must be supplied separately.
