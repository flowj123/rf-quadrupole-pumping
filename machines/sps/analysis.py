import os
import sys

# --- repo bootstrap: make the project root importable from any working dir ---
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from common.paths import RESULTS_ROOT, results_dir
# --- end bootstrap ---

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from common.plotting.mpl import uber_plot, uber_imshow, uber_scatter

# Summary plots are written here (alongside the curated sample outputs).
SAMPLES_DIR = results_dir("samples")

import matplotlib as mpl
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "mathtext.fontset": "cm",  # Computer Modern lookalike
})

# Path to the base results directory
# base_dir = './results/SPS_quad_pumping_bl_scan/'
# base_dir_vj = './results/SPS_voltage_jump_bl_scan/'

bunch_length_analysis = True
modulation_parameter_analysis = False

if bunch_length_analysis:

    # --- Configuration ---
    bl_values =  np.linspace(0.6, 1.5, 19) #np.linspace(0.5, 1.5, 21)

    folders = {
        "Quad Pumping": str(RESULTS_ROOT / "SPS_quad_pumping_bl_scan_noImpedance"),
        "Voltage Jump": str(RESULTS_ROOT / "SPS_voltage_jump_bl_scan_noImpedance"),
    }

    # Turn index to extract for each case
    turn_index = {
        "Quad Pumping": 140,
        "Voltage Jump": 'minimum'
    }

    results = {
        "Quad Pumping": {"initial_bl": [], "min_bl": [], "turn_bl": [], "compression": [], "max_compression": []},
        "Voltage Jump": {"initial_bl": [], "min_bl": [], "turn_bl": [], "compression": [], "max_compression": []}
    }

    # --- Data extraction ---
    for label, folder in folders.items():
        idx = turn_index[label]
        print(idx)

        for bl in bl_values:
            filename = os.path.join(folder, f"bunch_lengths_{round(bl, 4)}.npz")

            if not os.path.exists(filename):
                print(f"Missing file: {filename}")
                continue

            data = np.load(filename)
            fwhm = data["fwhm_save"][0]

            initial_bl = fwhm[0] * 1e9            # initial bunch length in ns

            if idx == 'minimum':
                idx = np.argmin(fwhm)
            
            if idx >= len(fwhm):
                print(f"Turn index {idx} out of range for file {filename}")
                continue

            turn_bl = fwhm[idx]                  # bunch length at chosen turn
            min_bl = np.min(fwhm)               # minimum bunch length during simulation
            compression = initial_bl / (turn_bl * 1e9)  # convert turn_bl to ns
            max_compression = initial_bl / (min_bl * 1e9)

            results[label]["initial_bl"].append(initial_bl)
            results[label]["min_bl"].append(min_bl * 1e9)
            results[label]["turn_bl"].append(turn_bl * 1e9)  # convert to ns for plotting
            results[label]["compression"].append(compression)
            results[label]["max_compression"].append(max_compression)

    # --- Plot 1: Bunch length at turn vs initial bunch length ---
    # plt.figure(figsize=(6, 5))

    uber_scatter(results["Quad Pumping"]["initial_bl"],
                results["Quad Pumping"]["turn_bl"],
                label="Quad Pumping (Turn 140)",
                marker="o",
                sorting=False)

    plt.scatter(results["Voltage Jump"]["initial_bl"],
                results["Voltage Jump"]["turn_bl"],
                label="Voltage Jump (Turn 90)",
                marker="s")

    plt.xlabel("Initial Bunch Length [ns]")
    plt.ylabel("Bunch Length at Selected Turn [ns]")
    plt.title("Bunch Length at Turn vs Initial Bunch Length")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAMPLES_DIR, "bunch_length_vs_initial_bl_noImpedance.png"), dpi=300)
    plt.show()

    # --- Plot 2: Compression factor vs initial bunch length ---
    uber_scatter(results["Quad Pumping"]["initial_bl"],
                results["Quad Pumping"]["compression"],
                label="Quad Pumping (Turn 140)",
                marker="o",
                sorting=False)

    plt.scatter(results["Voltage Jump"]["initial_bl"],
                results["Voltage Jump"]["compression"],
                label="Voltage Jump (Turn 90)",
                marker="s")

    plt.xlabel("Initial Bunch Length [ns]")
    plt.ylabel("Compression Factor")
    plt.title("Compression Factor vs Initial Bunch Length")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAMPLES_DIR, "compression_vs_initial_bl_noImpedance.png"), dpi=300)
    plt.show()

    uber_scatter(results["Quad Pumping"]["initial_bl"],
                results["Quad Pumping"]["max_compression"],
                label="Quad Pumping",
                marker="o",
                sorting=False)

    plt.scatter(results["Voltage Jump"]["initial_bl"],
                results["Voltage Jump"]["max_compression"],
                label="Voltage Jump",
                marker="s")

    plt.xlabel("Initial Bunch Length [ns]")
    plt.ylabel("Compression Factor")
    plt.title("Compression Factor vs Initial Bunch Length")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAMPLES_DIR, "max_compression_vs_initial_bl_noImpedance.png"), dpi=300)
    plt.show()



if modulation_parameter_analysis:
    mod_params = []
    min_bls = []
    first_minima = []
    second_minima = []

    # Loop over subdirectories
    for name in os.listdir(base_dir):
        dir_path = os.path.join(base_dir, name)
        print(f"Checking directory: {dir_path}")
        if os.path.isdir(dir_path): #and name.isdigit():
            mod_param = float(name)
            print("mod_param = ", mod_param)
            file_path = os.path.join(dir_path, 'bunch_lengths.npz')
            if os.path.isfile(file_path):
                data = np.load(file_path)
                if 'min_bl' in data:
                    if mod_param < 0.8:
                        min_bl = np.nanmin(data['fwhm_save'][0])
                        mod_params.append(mod_param)
                        min_bls.append(min_bl*1e9)
                    else:
                        min_bl = np.nanmin(data['fwhm_save'][0][:180])
                        mod_params.append(mod_param)
                        min_bls.append(min_bl*1e9)
                else:
                    print(f"'min_bl' not found in {file_path}")
            else:
                print(f"File not found: {file_path}")

    # Sort data by modulation parameter
    mod_params, min_bls = zip(*sorted(zip(mod_params, min_bls)))

    # Plotting
    plt.figure(figsize=(8, 5))
    plt.plot(mod_params, min_bls, marker='o')
    plt.xlabel('Modulation Parameter [Arb.]')
    plt.ylabel('Minimum Bunch Length [ns]')
    plt.title('Min Bunch Length vs Modulation Parameter')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
