# RF Quadrupole Pumping — longitudinal beam-dynamics simulations

Longitudinal [BLonD](https://blond.web.cern.ch/) simulations of the RF manipulation known as
**quadrupole pumping**, together with the **machine-development (MD)** scripts used to generate the
modulated RF voltage programmes on real hardware.

The method and these studies are described in
[J. Flowerdew *et al.*, "Quadrupole pumping for bunch shortening in the Proton Synchrotron and Super
Proton Synchrotron at CERN", IPAC2025, WEPS028](https://cds.cern.ch/record/2953604)
([doi:10.18429/JACoW-IPAC2025-WEPS028](https://doi.org/10.18429/JACoW-IPAC2025-WEPS028)) — see
[Reference](#reference) for the citation.

## What is quadrupole pumping?

The RF voltage amplitude is modulated at a frequency close to **twice the synchrotron frequency**
(2·f_s). This parametrically drives the bunch's **quadrupole ("breathing") mode**, so the bunch
length oscillates with a growing amplitude. By stopping the modulation at the right phase the bunch
can be left **shortened (compressed)** without the large energy spread a single fast voltage jump
would produce. The scripts here quantify that compression versus the initial bunch length, the
modulation depth/frequency, and intensity (impedance) effects, and compare quadrupole pumping
against the simpler **voltage-jump** (bunch-rotation) approach.

The manipulation has been studied for three machines:

| Folder | Machine | Context |
|--------|---------|---------|
| [machines/eic/](machines/eic/) | EiC-like collider ring | Study for the ALIVE collaboration |
| [machines/sps/](machines/sps/) | CERN **SPS** | Bunch shortening for the **AWAKE** experiment |
| [machines/ps/](machines/ps/)  | CERN **PS**  | Proof-of-principle, non-adiabatic bunch shortening |
| [md/](md/) | SPS (hardware) | Machine-development RF-voltage-modulation programmes |

## Repository layout

```
machines/        Simulation studies, one folder per machine (eic, sps, ps)
md/              Machine-development scripts that set modulated RF programmes (pyjapc)
analysis/        Notebooks analysing AWAKE/SPS MD measurement data (own requirements.txt)
common/          Shared code: plotting helpers, fitting/utility functions, path helpers
impedance/       Vendored impedance models + loaders (sps/, ps/) — large data via Git LFS
blond_common/    Vendored BLonD-common library (fitting, RF/ring datatypes)
tools/           Small standalone helpers (animation, transmission inspection, HTCondor submit)
results/         Simulation output (git-ignored; results/samples/ holds curated examples)
docs/            Notes and figures
```

See each machine folder's `README.md` for what every script does and how to run it, and
[analysis/README.md](analysis/README.md) for the measurement-analysis notebooks.

## Setup

`blond` (the tracking core) and the scientific stack are installed into a virtual environment.
The committed `env/` is **not** tracked — recreate it:

```bash
python -m venv env
# Windows:  env\Scripts\activate
# Linux/Mac: source env/bin/activate
pip install -r requirements.txt
pip install blond          # the BLonD tracking core (imported as `blond`)
```

`requirements.txt` lists the packages the simulation code needs (core + a few optional). The
measurement-analysis notebooks have their own, separate dependencies in
[analysis/requirements.txt](analysis/requirements.txt).

### Large data (Git LFS)

The impedance model data under `impedance/` is stored with **Git LFS**. Install it once before
cloning/pulling so the data materialises instead of pointer files:

```bash
git lfs install
git lfs pull        # if you cloned without LFS active
```

## Running a study

All scripts add the repository root to `sys.path` themselves and resolve every input/output path
relative to the repo root, so they can be launched from anywhere, e.g.:

```bash
python machines/sps/quad_pumping.py            # single SPS quadrupole-pumping run
python machines/sps/bl_scan.py                 # scan over initial bunch length
python machines/sps/analysis.py                # post-process a scan into compression plots
python machines/eic/quad_pumping_noimpedance.py
```

Output is written under `results/<case_name>/`. Curated example figures live in
[results/samples/](results/samples/).

## Known limitations

- The **PS** impedance toolbox (`impedance/ps/impedance_toolbox/.../miniblond`) imports
  `scipy.integrate.cumtrapz`, which was removed in recent SciPy (renamed `cumulative_trapezoid`).
  `machines/ps/rf_modulation_impedance.py` therefore needs an older SciPy, or a small compatibility
  shim, to run. The SPS and EiC studies are unaffected. See [machines/ps/README.md](machines/ps/README.md).

## Reference

If you use this work, please cite:

> J. Flowerdew, A. Lasheen, H. Damerau, I. Karpov and R. Heine,
> "Quadrupole pumping for bunch shortening in the Proton Synchrotron and Super Proton Synchrotron
> at CERN", *JACoW* **IPAC2025**, WEPS028 (2025).
> doi:[10.18429/JACoW-IPAC2025-WEPS028](https://doi.org/10.18429/JACoW-IPAC2025-WEPS028) ·
> [CERN Document Server](https://cds.cern.ch/record/2953604)

```bibtex
@article{Flowerdew:2953604,
      author        = "Flowerdew, Jake and Lasheen, Alexandre and Damerau, Heiko
                       and Karpov, Ivan and Heine, Ruben",
      title         = "{Quadrupole pumping for bunch shortening in the Proton
                       Synchrotron and Super Proton Synchrotron at CERN}",
      journal       = "JACoW",
      volume        = "IPAC2025",
      pages         = "WEPS028",
      year          = "2025",
      url           = "https://cds.cern.ch/record/2953604",
      doi           = "10.18429/JACoW-IPAC2025-WEPS028",
}
```
