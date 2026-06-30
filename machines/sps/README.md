# SPS — quadrupole pumping for AWAKE

Bunch shortening in the CERN SPS for the AWAKE experiment, with the SPS impedance model
(`impedance/sps/`). The main study lives in a single parametrised `run_sim(...)`; a driver
(`bl_scan.py`) sweeps a parameter and `analysis.py` post-processes the output.

## Scripts

| Script | What it does | Key knobs |
|--------|--------------|-----------|
| `quad_pumping.py` | Quadrupole-pumping simulation as one parametrised `run_sim(...)`. Every physics/output knob is a keyword argument. | `bunch_length_initial`, `modulation_parameter`, `load_impedance`, `time_shortening`, … |
| `double_voltage_jump.py` | The **voltage-jump** (bunch-rotation) alternative, `run_sim(bunch_length_initial)`. Case `SPS_voltage_jump_AWAKE`. | `load_impedance` |
| `bl_scan.py` | Driver: imports a study module and calls `run_sim` over a range of initial bunch lengths (0.5–1.5 ns). Swap the `from machines.sps.<study> import *` line to scan a different study. | `bl_array` |
| `analysis.py` | Reads the per-bunch-length `bunch_lengths_*.npz` files from a scan and produces compression / bunch-length-vs-initial-bunch-length summary plots into `results/samples/`. | `folders`, `turn_index` |

### `quad_pumping.py` presets

`run_sim(...)` defaults to the impedance-capable bunch-length-scan case. Three preset launchers
reproduce the three studies this file used to be split across (`quad_pumping.py`,
`quad_pumping_func.py`, `quad_pumping_noimpedance.py`):

| Preset | Scans | Notes | Case folder |
|--------|-------|-------|-------------|
| `run_bl_scan(bunch_length_initial)` | initial bunch length | impedance optional (`load_impedance`) | `SPS_quad_pumping_bl_scan_noImpedance` |
| `run_modulation_scan(modulation_parameter)` | modulation parameter | with impedance; one sub-folder per value | `SPS_quad_pumping/<modulation>` |
| `run_no_impedance(modulation_parameter)` | — (single run) | 400 GeV, 2nd/3rd harmonics, no intensity effects | `SPS_quad_pumping_noImpedance` |

`modulation_parameter = 1.0` drives exactly on the quadrupole resonance (2·f_s).

## Run

```bash
python machines/sps/bl_scan.py        # produce results/SPS_quad_pumping_bl_scan_noImpedance/...
python machines/sps/analysis.py       # summarise the scan into compression plots
```

Single case / preset:

```bash
python machines/sps/quad_pumping.py   # runs run_sim(bunch_length_initial=1.5e-9)
```

```python
from machines.sps.quad_pumping import run_modulation_scan, run_no_impedance
run_modulation_scan(0.8)
run_no_impedance()
```

Output goes to `results/<case_name>/`; the quadrupole-pumping vs voltage-jump summary figures are in
[../../results/samples/](../../results/samples/).
