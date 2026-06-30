# SPS — quadrupole pumping for AWAKE

Bunch shortening in the CERN SPS for the AWAKE experiment, with the SPS impedance model
(`impedance/sps/`). Most scripts define a `run_sim(...)` function and a small
`if __name__ == "__main__"` block that runs one case; `bl_scan.py` drives a parameter scan and
`analysis.py` post-processes the scan output.

## Scripts

| Script | What it does | Key knobs |
|--------|--------------|-----------|
| `quad_pumping.py` | Quadrupole-pumping run as `run_sim(bunch_length_initial)`. Case `SPS_quad_pumping_bl_scan_noImpedance`. | `load_impedance`, `modulation_parameter`, `time_shortening` |
| `quad_pumping_func.py` | Same study wrapped to scan the **modulation parameter**: `run_sim(modulation_parameter)`, writing one sub-folder per value. | `modulation_parameter` |
| `quad_pumping_noimpedance.py` | Quadrupole pumping **without** intensity effects (fast, no impedance). | `modulation_parameter`, `time_shortening` |
| `double_voltage_jump.py` | The **voltage-jump** (bunch-rotation) alternative, `run_sim(bunch_length_initial)`. Case `SPS_voltage_jump_AWAKE`. | `load_impedance` |
| `instabilities.py` | RF-voltage modulation / noise study probing longitudinal stability. | `modulation_parameter`, `modulation_amplitude`, `fs_polarity` |
| `bl_scan.py` | Driver: imports a study module and calls `run_sim` over a range of initial bunch lengths (0.5–1.5 ns). Swap the `from machines.sps.<study> import *` line to scan a different study. | `bl_array` |
| `analysis.py` | Reads the per-bunch-length `bunch_lengths_*.npz` files from a scan and produces compression / bunch-length-vs-initial-bunch-length summary plots into `results/samples/`. | `folders`, `turn_index` |

## Run

```bash
python machines/sps/bl_scan.py        # produce results/SPS_quad_pumping_bl_scan_noImpedance/...
python machines/sps/analysis.py       # summarise the scan into compression plots
```

Single case:

```bash
python machines/sps/quad_pumping.py
```

Output goes to `results/<case_name>/`; the quadrupole-pumping vs voltage-jump summary figures are in
[../../results/samples/](../../results/samples/).
