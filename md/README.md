# Machine-development (MD) scripts

Scripts used during SPS machine-development sessions to build and send **modulated RF voltage
programmes** to the hardware. They talk to the CERN control system through
[`pyjapc`](https://gitlab.cern.ch/scripting-tools/pyjapc) and therefore only run on a machine with
access to JAPC/CMW (a CERN control-room or technical-network host) — not as offline simulations.

| Script | Purpose |
|--------|---------|
| `GenerateModulatedVoltageProgram_SPS.py` | Generate and set a modulated RF voltage programme on the SPS. |
| `GenerateModulatedGlobalVoltageProgramme_2024_09_13.py` | Variant generating the global (total) modulated voltage programme. |
| `*.ipynb` | Notebook versions used interactively during the MD sessions. |

These mirror, on real hardware, the voltage modulation modelled by the simulation studies under
[`../machines/`](../machines/).
