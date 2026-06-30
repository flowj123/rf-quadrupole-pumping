# coding: utf-8
"""SPS quadrupole-pumping (and voltage-modulation) bunch-shortening simulation.

A single, parametrised `run_sim(...)` replaces what used to be three near-duplicate
scripts. The three original behaviours are preserved exactly as preset launchers:

    run_bl_scan(bunch_length_initial)     # former quad_pumping.py  (scan initial bunch length)
    run_modulation_scan(modulation_parameter)  # former quad_pumping_func.py (scan modulation)
    run_no_impedance(modulation_parameter)      # former quad_pumping_noimpedance.py

Every knob that differed between the three scripts is a keyword argument of `run_sim`,
defaulting to the bunch-length-scan (impedance-capable) case. See the presets at the
bottom of the file for the exact parameter set each study used.
"""

import sys
import os

# --- repo bootstrap: make the project root importable from any working dir ---
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from common.paths import results_dir, COLORMAP_FILE, MEASUREMENT_DATA
# --- end bootstrap ---

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from common.plotting.mpl import uber_plot, uber_imshow

# BLonD imports
from blond.input_parameters.ring import Ring
from blond.input_parameters.rf_parameters import RFStation
from blond.beam.beam import Proton, Beam
from blond.beam.profile import Profile, CutOptions
from blond.impedances.impedance import (InducedVoltageFreq, InducedVoltageTime,
                                        InductiveImpedance,
                                        TotalInducedVoltage)
from impedance.sps.impedance_scenario import scenario, impedance2blond
from blond.trackers.tracker import RingAndRFTracker, FullRingAndRF
from blond.beam.distributions_multibunch import match_beam_from_distribution
from blond.plots.plot import Plot

# BLonD common imports
from blond_common.fitting.profile import gaussian_fit

import matplotlib as mpl
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "mathtext.fontset": "cm",  # Computer Modern lookalike
})

# Physical constants
c0 = 299792458  # Speed of light in vacuum (m/s)
e0 = 1.602176634e-19  # Elementary charge (C)
m_nucleon = 931.49401372e6  # Nucleon mass in eV/c^2
m_proton = 938.272081358e6  # Proton rest mass in eV/c^2


def run_sim(
    bunch_length_initial=1.4e-9,
    modulation_parameter=0.94 * (373.57 / 397.8),
    load_impedance=False,
    *,
    # --- machine / beam physics ---
    energy_above_rest=200e9,          # particle_energy = m_proton + energy_above_rest
    gamma_trans=18,
    circumference=6911.5,
    rf_harmonic=4620,
    rf_voltage=7.5e6,                 # used for the synchrotron-frequency calculation
    rf_voltage_scaling=5e6,           # peak of the modulated RF programme (was rf_voltage_max/2)
    first_harmonic_factor=1,
    second_harmonic_factor=0.0,
    third_harmonic_factor=0.0,
    intensity_per_bunch=1.0e11,
    n_macroparticles_per_bunch=1e6,
    n_bins_per_bunch=2 ** 10,
    adjusted_4sig_factor=0.8,         # adjusted_4sig = factor * bunch_length
    # --- modulation ---
    modulation_phase=np.pi / 2,       # pi/2 -> cosine modulation; 0 -> sine modulation
    modulation_freq_factor=1.0,       # extra scaling of the modulation frequency
    # --- tracking / matching ---
    time_shortening=5000e-6,
    interpolation=True,
    match_n_iterations=20,
    n_points_potential=int(1e3),
    cut_left_factor=0.0,
    cut_right_factor=1.0,
    # --- output ---
    case_name='SPS_quad_pumping_bl_scan_noImpedance',
    output_subfolder=None,            # extra sub-folder (e.g. per modulation value)
    scan_label=None,                  # filename suffix; default '_<bunch length in ns>'
    save_fwhm_npz=True,
    save_distribution_npz=False,
    save_distribution_png=False,
    save_datamatrix=True,
    profile_plot_turn=140,            # save a profile snapshot at this turn (None to skip)
    # --- diagnostics ---
    dt_plt=10,
    E_min=-1e9,
    E_max=1e9,
    plot_turns=False,
    plot_animation=False,
    plot_save_turns=False,
    plot_rf_bucket=False,
    plot_sim_vs_measurement=False,
    print_parameters=False,
):
    """Run one quadrupole-pumping simulation. See the module docstring and presets."""

    scan_parameter = round(bunch_length_initial * 1e9, 4)
    if scan_label is None:
        scan_label = f'_{scan_parameter}'

    folder = case_name if output_subfolder is None else os.path.join(case_name, output_subfolder)
    results_folder = results_dir(folder)

    particle_charge = 1
    particle_rest_mass = m_proton
    particle_energy = particle_rest_mass + energy_above_rest

    # Beam parameters
    n_bunches = 1
    intensity = intensity_per_bunch * n_bunches
    n_macroparticles = int(n_macroparticles_per_bunch * n_bunches)
    bunch_length_max = bunch_length_initial
    adjusted_4sig = adjusted_4sig_factor * bunch_length_max
    adjusted_full_bl = bunch_length_max
    adjusted_exponent = ((2 * adjusted_full_bl / adjusted_4sig) ** 2. - 3) / 2. - 0.5
    bunch_spacing_buckets = 1

    # Relativistic quantities
    particle_gamma = particle_energy / particle_rest_mass
    particle_beta = np.sqrt(1 - 1 / particle_gamma ** 2)
    particle_eta = 1 / gamma_trans ** 2 - 1 / particle_gamma ** 2  # Slip factor
    rev_omega = 2 * np.pi * particle_beta * c0 / circumference

    # Synchrotron frequency
    synchrotron_omega = np.sqrt(
        particle_charge * rf_voltage * rf_harmonic * abs(particle_eta) * rev_omega ** 2 /
        (2 * np.pi * particle_energy * particle_beta ** 2)
    )

    if print_parameters:
        bucket_height = np.sqrt(
            2 * particle_energy * particle_beta ** 2 * particle_charge * rf_voltage /
            (np.pi * rf_harmonic * abs(particle_eta))
        )
        bucket_area = (
            8 * np.sqrt(2) / (rf_harmonic * rev_omega) *
            np.sqrt(particle_energy * particle_beta ** 2 * particle_charge * rf_voltage /
                    (np.pi * rf_harmonic * abs(particle_eta)))
        )
        print(f"E_kin = {(particle_energy - particle_rest_mass) / 1e9} GeV")
        print(f"E = {particle_energy / 1e9} GeV")
        print(f"h = {rf_harmonic}, U_RF = {rf_voltage / 1e3} kV")
        print(f"beta = {particle_beta}, gamma = {particle_gamma}, eta = {particle_eta}")
        print(f"f_rev = {rev_omega / (2 * np.pi) * 1e-3} kHz")
        print(f"f_s = {synchrotron_omega / (2 * np.pi)} Hz")
        print(f"A_B = {bucket_area} eVs, dE_B = {bucket_height / 1e6} MeV")

    rf_period = 1 / (rf_harmonic * rev_omega / (2 * np.pi))
    print(f"T_RF = {rf_period * 1e9} ns, total bunch length = {bunch_length_max * 1e9} ns")

    # RF bucket / bunch potential diagnostic
    if plot_rf_bucket:
        def normalized_potential(phi):
            return 1 - np.cos(phi)

        bunch_length_angle = bunch_length_max / rf_period * np.pi
        phi_values = np.linspace(-np.pi, np.pi, 1000)

        def bucket_potential(phi):
            return np.sqrt(2) * np.sqrt(normalized_potential(np.pi) - normalized_potential(phi))

        def bunch_potential(phi):
            return np.sqrt(2) * np.sqrt(normalized_potential(bunch_length_angle) - normalized_potential(phi))

        mask = phi_values <= bunch_length_angle
        plt.figure('RF_bucket', clear=True)
        plt.plot(phi_values, np.abs(bucket_potential(phi_values)), label="Bucket Upper Bound")
        plt.plot(phi_values, -np.abs(bucket_potential(phi_values)), label="Bucket Lower Bound")
        plt.plot(phi_values[mask], np.abs(bunch_potential(phi_values[mask])), label="Bunch Upper Bound")
        plt.plot(phi_values[mask], -np.abs(bunch_potential(phi_values[mask])), label="Bunch Lower Bound")
        plt.xlabel("Phase (phi)")
        plt.ylabel("Potential")
        plt.title("Synchrotron Bucket and Bunch Length")
        plt.grid(True)
        plt.show()

    # Modulated RF voltage programme
    modulation_frequency = 2 * synchrotron_omega * modulation_parameter * modulation_freq_factor
    print("Modulation frequency = ", modulation_frequency / (2 * np.pi))

    def rf_program_func(t, phi=0):
        modulation = 1 + np.sin(modulation_frequency * t + phi + modulation_phase)
        return modulation * rf_voltage_scaling

    # --- BLonD set-up ---
    particle_type = Proton()
    momentum = particle_rest_mass * particle_beta * particle_gamma
    momentum_compaction = 1. / gamma_trans ** 2

    n_rf_systems = 3
    harmonic_number = [rf_harmonic, 2 * rf_harmonic, 3 * rf_harmonic]

    data_dt, data_dE = [], []

    ring = Ring(circumference, momentum_compaction, momentum, particle_type)
    n_turns = int(round(time_shortening / ring.t_rev[0]))
    ring = Ring(circumference, momentum_compaction, momentum, particle_type, n_turns)

    rf_program = rf_program_func(ring.cycle_time)
    phi_program = np.zeros(len(rf_program))
    phi_program_2 = np.ones(len(rf_program)) * np.pi / (2 * rf_harmonic)
    phi_program_3 = np.zeros(len(rf_program))

    rf_params = RFStation(
        ring, harmonic_number,
        [first_harmonic_factor * rf_program, second_harmonic_factor * rf_program,
         third_harmonic_factor * rf_program],
        [phi_program, phi_program_2, phi_program_3],
        n_rf_systems)

    beam = Beam(ring, n_macroparticles, intensity)

    cut_opt = CutOptions(n_slices=n_bins_per_bunch,
                         cut_left=cut_left_factor * rf_params.t_rf[0, 0],
                         cut_right=cut_right_factor * rf_params.t_rf[0, 0],
                         cuts_unit='s')
    profile = Profile(beam, CutOptions=cut_opt)

    # Impedance
    if load_impedance:
        frequencyResolution = 44e3  # Hz; 44 kHz ~ f_rev
        modelStr = 'futurePostLS2'
        impScenario = scenario(modelStr + '_SPS.txt')
        impModel = impedance2blond(impScenario.table_impedance)
        impFreq = InducedVoltageFreq(beam, profile, impModel.impedanceList,
                                     frequencyResolution)
        longitudinal_intensity = TotalInducedVoltage(beam, profile, [impFreq])
    else:
        longitudinal_intensity = None

    longitudinal_tracker = RingAndRFTracker(
        rf_params, beam, interpolation=interpolation,
        Profile=profile, total_induced_voltage=longitudinal_intensity)
    full_tracker = FullRingAndRF([longitudinal_tracker])

    distribution_options = {'type': 'binomial', 'exponent': adjusted_exponent,
                            'bunch_length': adjusted_full_bl,
                            'bunch_length_fit': 'full',
                            'density_variable': 'Hamiltonian'}

    match_beam_from_distribution(beam, full_tracker, ring,
                                 distribution_options, n_bunches,
                                 bunch_spacing_buckets,
                                 total_induced_voltage=longitudinal_intensity,
                                 n_iterations=match_n_iterations,
                                 n_points_potential=n_points_potential)

    profile.track()
    if load_impedance:
        longitudinal_intensity.induced_voltage_sum()

    fwhm_save = np.zeros((n_bunches, ring.n_turns + 1))
    profile.fwhm()
    fwhm_save[0, 0] = profile.bunchLength

    # Profile-evolution matrix (waterfall)
    dataMatrix = np.zeros((n_turns + 1, profile.n_slices))
    dataMatrix[0, :] = np.array(profile.n_macroparticles)
    dataMatrix_extent = None

    plots = Plot(ring, rf_params, beam, dt_plt, ring.n_turns,
                 cut_left_factor * rf_params.t_rf[0, 0], cut_right_factor * rf_params.t_rf[0, 0],
                 E_min, E_max, show_plots=False, separatrix_plot=True)

    # Tracking loop
    for turn in range(ring.n_turns):
        if turn % 10 == 0:
            print("Turn: ", turn)

        full_tracker.track()
        profile.track()
        beam.losses_longitudinal_cut(0.01 * rf_params.t_rf[0, 0], 0.99 * rf_params.t_rf[0, 0])
        beam.eliminate_lost_particles()

        if load_impedance:
            longitudinal_intensity.induced_voltage_sum()

        profile.fwhm()
        fwhm_save[0, turn + 1] = profile.bunchLength

        if turn > 0:
            dataMatrix[turn, :] = np.array(profile.n_macroparticles)
            dataMatrix_extent = [profile.bin_centers[0] * 1e9,
                                 profile.bin_centers[-1] * 1e9, 0, turn]

        if profile_plot_turn is not None and turn == profile_plot_turn:
            uber_plot(profile.bin_centers * 1e9, profile.n_macroparticles,
                      xlabel='Time $\\tau$ [$\\mathrm{ns}$]',
                      ylabel="Number of particles")
            plt.savefig(results_folder + f'/bunch_profile_turn_{profile_plot_turn}_' + str(scan_parameter) + '.png')

        if plot_turns:
            plots.track()

        if plot_animation and turn % dt_plt == 0:
            data_dt.append(beam.dt * 1e9)
            data_dE.append(beam.dE / 1e6)

        if plot_save_turns and turn % dt_plt == 0:
            plt.figure(f'Bunch distribution turn {turn}')
            plt.clf()
            plt.plot(beam.dt * 1e9, beam.dE / 1e6, '.')
            plt.xlabel('$\\Delta t$ [ns]')
            plt.ylabel('$\\Delta E$ [MeV]')
            plt.tight_layout()
            plt.savefig(results_folder + '/bunch_distribution_turn_' + str(turn) + '.png')

    print("Initial bunch length: ", fwhm_save[0][0])
    print("Minimum bunch length: ", np.nanmin(fwhm_save))
    print("Bunch length ratio: ", fwhm_save[0][0] / np.nanmin(fwhm_save))

    # --- saving / plotting results ---
    if save_fwhm_npz:
        np.savez(results_folder + f"/bunch_lengths{scan_label}.npz",
                 init_bl=fwhm_save[0][0],
                 min_bl=np.nanmin(fwhm_save),
                 bl_ratio=fwhm_save[0][0] / np.nanmin(fwhm_save),
                 fwhm_save=fwhm_save,
                 cycle_time=ring.cycle_time)

    if save_datamatrix and dataMatrix_extent is not None:
        plt.figure('Profile')
        plt.clf()
        uber_imshow(dataMatrix[:turn, :].T, extent=dataMatrix_extent)
        plt.xlabel('Time $\\tau$ [$\\mathrm{ns}$]')
        plt.ylabel('Turn')
        plt.savefig(results_folder + f'/dataMatrix{scan_label}.png')

    if plot_sim_vs_measurement:
        turns = np.arange(len(fwhm_save[0, :])) + 210 + 8
        measured_data = np.load(MEASUREMENT_DATA)
        turns_measured = measured_data['turns']
        fwhm_values_QP = measured_data['fwhm_values_QP']
    else:
        turns = np.arange(len(fwhm_save[0, :]))

    uber_plot(turns, fwhm_save[0, :] * 1e9,
              figname='Bunch lengths',
              label='FWHM->4$\\sigma$ (BLonD)',
              sorting=False,
              linestyle='--',
              xlabel='Turn',
              ylabel="Bunch length [ns]",
              ylim=(0, 4),
              grid=True)

    if plot_sim_vs_measurement:
        plt.plot(turns_measured, fwhm_values_QP, label='FWHM->4$\\sigma$ (Measured)', color='tab:orange')
        plt.legend(loc='upper left')
        plt.tight_layout()
        plt.savefig(results_folder + '/bunch_lengths_sim_vs_measurement_QP.png')
    else:
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(results_folder + f'/bunch_lengths{scan_label}.png')

    if save_distribution_png:
        plt.figure('Bunch distribution')
        plt.clf()
        plt.plot(beam.dt * 1e9, beam.dE / 1e6, '.')
        plt.xlabel('$\\Delta t$ [ns]')
        plt.ylabel('$\\Delta E$ [MeV]')
        plt.tight_layout()
        plt.savefig(results_folder + '/bunch_distribution.png')

    if save_distribution_npz:
        np.savez(results_folder + '/bunch_distribution.npz',
                 beam_dt=beam.dt, beam_dE=beam.dE)

    if plot_animation:
        fig = plt.figure('Animation')
        axis = plt.axes(xlim=(100, 200), ylim=(-10, 10),
                        xlabel='$\\Delta t$ [ns]', ylabel='$\\Delta E$ [MeV]')
        scatter_plot, = axis.plot([], [], linestyle="", marker='.')

        def init():
            scatter_plot.set_data([], [])
            return scatter_plot,

        def animate(i):
            scatter_plot.set_data(data_dt[i], data_dE[i])
            return scatter_plot,

        anim = FuncAnimation(fig, animate, init_func=init, frames=len(data_dt),
                             interval=dt_plt, blit=True)
        anim.save(results_folder + '/bunch_rotation.gif', writer='pillow', fps=15)

    return fwhm_save


# --- Presets reproducing the three former scripts ------------------------------

def run_bl_scan(bunch_length_initial=1.4e-9):
    """Former quad_pumping.py: scan over the initial bunch length (impedance optional)."""
    return run_sim(bunch_length_initial=bunch_length_initial)


def run_modulation_scan(modulation_parameter=0.8):
    """Former quad_pumping_func.py: scan over the modulation parameter, with impedance."""
    return run_sim(
        bunch_length_initial=1.40e-9,
        modulation_parameter=modulation_parameter,
        load_impedance=True,
        modulation_freq_factor=373.57 / 397.8,
        match_n_iterations=7,
        case_name='SPS_quad_pumping',
        output_subfolder=str(modulation_parameter),
        scan_label='',
        save_distribution_npz=True,
        save_distribution_png=True,
        save_datamatrix=False,
        profile_plot_turn=None,
    )


def run_no_impedance(modulation_parameter=0.80):
    """Former quad_pumping_noimpedance.py: 400 GeV, multi-harmonic, no intensity effects."""
    return run_sim(
        bunch_length_initial=1.3e-9,
        modulation_parameter=modulation_parameter,
        load_impedance=False,
        energy_above_rest=400e9,
        rf_voltage=0.5 * 15e6,
        rf_voltage_scaling=0.5 * 15e6,
        second_harmonic_factor=0.264,
        third_harmonic_factor=0.048,
        modulation_phase=0.0,
        adjusted_4sig_factor=11.4 / 14.6,
        time_shortening=8000e-6,
        interpolation=False,
        match_n_iterations=1,
        n_points_potential=int(1e4),
        cut_left_factor=0.05,
        cut_right_factor=0.95,
        dt_plt=5,
        case_name='SPS_quad_pumping_noImpedance',
        scan_label='',
        save_fwhm_npz=False,
        save_distribution_npz=True,
        save_distribution_png=True,
        save_datamatrix=False,
        profile_plot_turn=None,
    )


if __name__ == "__main__":
    run_sim(bunch_length_initial=1.5e-9)
