import sys
import numpy as np

# --- repo bootstrap: make the project root importable from any working dir ---
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# --- end bootstrap ---

# Initial-bunch-length scan driver: imports a study module (which defines
# run_sim) and calls it for each value. Swap the import to scan another study.
from machines.sps.quad_pumping import *
# from machines.sps.double_voltage_jump import *

def main():
    bl_array = np.linspace(0.5e-9, 1.5e-9, 21)
    for i in bl_array:
        print(f"Running simulation with mp = {i}")
        run_sim(i)
        print("Simulation complete.\n")

if __name__ == "__main__":
    main()
