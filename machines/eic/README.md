# EiC — quadrupole pumping for the ALIVE collaboration

Quadrupole-pumping bunch shortening in an EiC-like collider ring, studied for the ALIVE
collaboration. The impedance variant reuses the (scaled) SPS impedance model from `impedance/sps/`.

## Scripts

| Script | What it does | Key knobs |
|--------|--------------|-----------|
| `quad_pumping.py` | Quadrupole-pumping run **with** intensity effects (SPS impedance, scaled by `impScale`). Case `EiC_quad_pumping`. | `load_impedance`, `rf_pumping_on`, `modulation_parameter`, `time_shortening`, `impScale` |
| `quad_pumping_noimpedance.py` | Quadrupole pumping / voltage jump **without** impedance, set by `sim_setup` (`'quad_pumping'` or `'voltage_jump'`). Case `EiC_<sim_setup>_bl_scan`. | `sim_setup`, `modulation_parameter`, `time_shortening`, `start_turn` |

`modulation_parameter = 1.0` corresponds to driving exactly on the quadrupole resonance (2·f_s);
the studies typically start slightly off-resonance (~0.945).

## Run

```bash
python machines/eic/quad_pumping_noimpedance.py   # fast, no intensity effects
python machines/eic/quad_pumping.py               # with SPS impedance
```

Output goes to `results/<case_name>/`.
