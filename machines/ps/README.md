# PS — proof-of-principle non-adiabatic bunch shortening

Proof-of-principle study of non-adiabatic bunch shortening in the CERN PS with intensity effects
(original longitudinal model by A. Lasheen, edited by J. Flowerdew). The full PS impedance stack
(loader, toolbox and ~113 MB of model data) lives in [`impedance/ps/`](../../impedance/ps/) and is
put on `sys.path` by the script's bootstrap.

## Scripts

| Script | What it does |
|--------|--------------|
| `rf_modulation_impedance.py` | Single-bunch PS bunch-shortening simulation with the PS impedance model. Uses `SPS_parameters`, `PS_bunch_rotation_generation`, `impedance_loader` and `impedance_toolbox` from `impedance/ps/`. Case `PS_impedance`. |
| `bunch_rotation_generation.py` | Standalone generator of the 40 MHz / 80 MHz voltage and phase programmes used for PS bunch rotation. (A coupled copy used by `rf_modulation_impedance.py` lives in `impedance/ps/`.) |

## Run

```bash
python machines/ps/rf_modulation_impedance.py
```

Output goes to `results/PS_impedance/` (bunch lengths, distributions, transmission).

## Known limitation (SciPy)

The vendored `impedance/ps/impedance_toolbox/.../miniblond` imports
`scipy.integrate.cumtrapz`, which recent SciPy removed (renamed to `cumulative_trapezoid`).
With the SciPy in `env/`, `rf_modulation_impedance.py` fails on that import. To run the PS study,
either install an older SciPy (where `cumtrapz` exists) or add a compatibility shim, e.g. in the
affected `miniblond` modules:

```python
try:
    from scipy.integrate import cumtrapz
except ImportError:  # SciPy >= 1.14
    from scipy.integrate import cumulative_trapezoid as cumtrapz
```

The SPS and EiC studies do not use this toolbox and are unaffected.
