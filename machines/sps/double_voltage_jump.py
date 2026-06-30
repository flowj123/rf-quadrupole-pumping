# coding: utf-8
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
# sys.path.append('../../pymodules/blond')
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
	
from blond.trackers.utilities import synchrotron_frequency_distribution

# BLonD common imports
from blond_common.fitting.profile import gaussian_fit

import matplotlib as mpl
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "mathtext.fontset": "cm",  # Computer Modern lookalike
})

case_name = 'SPS_voltage_jump_AWAKE'
results_folder = results_dir(case_name)

load_impedance = True
plot_turns = False
plot_animation = False
plot_save_turns = False
plot_rf_bucket = False
plot_sim_vs_measurement = False
print_parameters = False

modulation_parameter = 0.94 * (373.57/397.8) #0.96 #0.8 # init was 0.945
time_shortening = 4000e-6 #5000e-6
start_turn = 10
jump_length_turns = 45
end_turn = start_turn + jump_length_turns
jump_voltage_ratio = 0.0 #0.1

# Plotting parameters
dt_plt = 10 # <----- Number of turns between phase space plots
E_min = -1e9
E_max = 1e9

# Cutting parameters
cut_left_factor = 0.0
cut_right_factor = 1.0

datamatrix_output_step = 1

# Define constants
c0 = 299792458  # Speed of light in vacuum (m/s)
e0 = 1.602176634 * 10**-19  # Elementary charge (C)
m_nucleon = 931.49401372 * 10**6  # Nucleon mass in eV/c^2
m_proton = 938.272081358 * 10**6  # Proton mass in eV/c^2

particle_rest_mass = m_proton  # Proton rest mass in eV/c^2
particle_energy = particle_rest_mass + 200e9  #200e9 Particle energy in eV

if 'AWAKE' in case_name:
    particle_energy = particle_rest_mass + 400e9  #400e9 Particle energy in eV

# Machine parameters
circumference = 6911.5  # EIC circumference in meters
gamma_trans = 18  # Gamma transition factor (dimensionless)
particle_rest_mass = m_proton  # Proton rest mass in eV/c^2
particle_charge = 1  # Proton charge (elementary units)

def run_sim(bunch_length_initial = 1.0e-9):
    scan_parameter = round(bunch_length_initial*1e9, 4)
    if 'AWAKE' in case_name:
        scan_parameter = jump_length_turns

    # Beam parameters
    n_bunches = 1
    n_macroparticles_per_bunch = 1e6 #1e6
    intensity_per_bunch = 1.0e11
    if 'AWAKE' in case_name:
        intensity_per_bunch = 3.0e11
    intensity = intensity_per_bunch * n_bunches
    n_macroparticles = int(n_macroparticles_per_bunch * n_bunches)
    bunch_length_max = bunch_length_initial  #1.40e-9  # Maximum bunch length
    adjusted_4sig = 0.8*bunch_length_max  #(11.4e-9/14.6e-9) * bunch_length_max
    adjusted_full_bl = bunch_length_max
    adjusted_exponent = ((2 * adjusted_full_bl / adjusted_4sig)**2. - 3) / 2. - 0.5

    # Profile parameters
    n_bins_per_bunch = 2**10
    bunch_spacing_buckets = 1

    # RF harmonic and voltage
    rf_harmonic = 4620 #2600 #
    rf_voltage =  7.5e6 #254e6  # RF voltage in volts (V) 7.5e6 # [V]
    rf_voltage_max = 10e6 #10e6 #13.5e6 #14e6
    if 'AWAKE' in case_name:
        rf_voltage_max = 13.5e6 #10e6 #13.5e6 #14e6
    first_harmonic_factor = 1
    second_harmonic_factor = 0 #0.264
    third_harmonic_factor = 0 #0.048

    # Calculations
    particle_gamma = particle_energy / particle_rest_mass  # Relativistic gamma factor
    particle_beta = np.sqrt(1 - 1 / particle_gamma**2)  # Relativistic beta factor

    particle_eta = 1 / gamma_trans**2 - 1 / particle_gamma**2  # Slip factor
    rev_omega = 2 * np.pi * particle_beta * c0 / circumference  # Revolution frequency in radians per second

    # Synchrotron frequency
    synchrotron_omega = np.sqrt(
        particle_charge * rf_voltage * rf_harmonic * abs(particle_eta) * rev_omega**2 /
        (2 * np.pi * particle_energy * particle_beta**2)
    )

    # Bucket height
    bucket_height = np.sqrt(
        2 * particle_energy * particle_beta**2 * particle_charge * rf_voltage /
        (np.pi * rf_harmonic * abs(particle_eta))
    )

    # Bucket area
    bucket_area = (
        8 * np.sqrt(2) / (rf_harmonic * rev_omega) *
        np.sqrt(
            particle_energy * particle_beta**2 * particle_charge * rf_voltage /
            (np.pi * rf_harmonic * abs(particle_eta))
        )
    )

    # Trajectory normalization factor
    trajectory_normalization_factor = (
        particle_energy * particle_beta**2 /
        (rf_harmonic * abs(particle_eta) * rev_omega)
    )

    # Area normalization factor
    area_normalization_factor = (
        particle_energy * particle_beta**2 /
        (rf_harmonic**2 * rev_omega**2 * abs(particle_eta))
    )

    # Output Results
    if print_parameters:
        print(f"E_kin = {(particle_energy - particle_rest_mass) / 10**9} GeV")
        print(f"E = {particle_energy / 10**9} GeV")
        print(f"p = {particle_rest_mass * particle_beta * particle_gamma / 10**9} GeV/c")

        print(f"h = {rf_harmonic}")
        print(f"f_RF = {rf_harmonic * rev_omega / (2 * np.pi) / 10**6} MHz")
        print(f"U_RF = {rf_voltage / 10**3} kV")

        print(f"β = {particle_beta}")
        print(f"γ = {particle_gamma}")
        print(f"η = {particle_eta}")
        print(f"f_rev = {rev_omega / (2 * np.pi) * 10**-3} kHz")

        print(f"f_s = {synchrotron_omega / (2 * np.pi)} Hz")
        print(f"A_B = {bucket_area} eVs")
        print(f"ΔE_B = {bucket_height / 10**6} MeV")
        print(f"Δp/p_B = {bucket_height / particle_energy / particle_beta**2}")

        print(f"Area normalization factor: {area_normalization_factor} eVs/(rad s⁻¹)")
        print(f"Trajectory normalization factor: {trajectory_normalization_factor} eV/s⁻¹")

    # Constants
    rev_omega = 2 * np.pi * particle_beta * c0 / circumference  # Revolution frequency
    rf_period = 1 / (rf_harmonic * rev_omega / (2 * np.pi))  # RF period

    # Output the RF period and total bunch length
    print(f"T_RF = {rf_period * 10**9} ns, total bunch length = {bunch_length_max * 10**9} ns")

    # Define normalized voltage and potential as functions
    def normalized_voltage(phi):
        return np.sin(phi)

    def normalized_potential(phi):
        return 1 - np.cos(phi)

    # Constants for the bucket length and bunch length angle
    bucket_length = np.pi
    bunch_length_angle = bunch_length_max / rf_period * np.pi
    print("Bunch length angle = ", bunch_length_angle)

    # Set up phi values for the plot
    phi_values = np.linspace(-np.pi, np.pi, 1000)

    # Define the functions for the plot
    def bucket_potential(phi):
        return np.sqrt(2) * np.sqrt(normalized_potential(bucket_length) - normalized_potential(phi))

    def bunch_potential(phi):
        return np.sqrt(2) * np.sqrt(normalized_potential(bunch_length_angle) - normalized_potential(phi))

    # Generate plot
    if plot_rf_bucket:
        plt.figure('RF_bucket', clear=True)
        plt.plot(phi_values, np.abs(bucket_potential(phi_values)), label="Bucket Upper Bound")
        plt.plot(phi_values, -np.abs(bucket_potential(phi_values)), label="Bucket Lower Bound")
        plt.plot(phi_values[phi_values <= bunch_length_angle], np.abs(bunch_potential(phi_values[phi_values <= bunch_length_angle])), label="Bunch Upper Bound")
        plt.plot(phi_values[phi_values <= bunch_length_angle], -np.abs(bunch_potential(phi_values[phi_values <= bunch_length_angle])), label="Bunch Lower Bound")

        # Add labels and legend
        plt.xlabel("Phase (phi)")
        plt.ylabel("Potential")
        plt.title("Synchrotron Bucket and Bunch Length")
        #plt.legend()
        plt.grid(True)
        plt.show()

    rf_voltage_scaling = rf_voltage_max/2 #15e6 #0.5*1.003 * 446 * 10**6  # Scaled RF voltage
    modulation_frequency = 2 * synchrotron_omega * modulation_parameter  # Modulation frequency
    print("Modulation frequency = ", modulation_frequency/(2*np.pi))

    # Define the RF system function
    def rf_program_func(t, phi=0):
        rf_voltages = rf_voltage_scaling #np.array([rf_voltage_scaling, 0.264 * rf_voltage_scaling, 0.048 * rf_voltage_scaling])
        
        modulation = 1 + np.sin(modulation_frequency * t + phi + (np.pi / 2)) 
        
        # Modulate the voltages
        modulated_voltages = modulation * rf_voltages
        
        return modulated_voltages #np.array([rf_harmonics, rf_phases, modulated_voltages])

    def rf_voltage_jump(t, V_jump, start_turn, end_turn):
        """
        Creates a voltage jump from current value to V_jump between start_time and end_time.
        
        Parameters:
        -----------
        t : array-like
            Time array
        V_jump : float
            Target voltage to jump to
        start_time : float
            Time to start the transition
        end_time : float
            Time to end the transition
        
        Returns:
        --------
        array
            Voltage values at each time point
        """
        start_time = start_turn / (rev_omega / (2 * np.pi))
        end_time = end_turn / (rev_omega / (2 * np.pi))

        voltage = np.zeros_like(t)
        
        # Before start_time: use initial voltage (0 or your base voltage)
        mask_before = t < start_time
        voltage[mask_before] = rf_voltage_max  # or replace with your initial voltage
        
        # During transition: linear ramp from 0 to V_jump
        mask_transition = (t >= start_time) & (t <= end_time)
        # transition_progress = (t[mask_transition] - start_time) / (end_time - start_time)
        voltage[mask_transition] = V_jump 
        
        # After end_time: maintain V_jump
        mask_after = t > end_time
        voltage[mask_after] = rf_voltage_max
        
        return voltage

    # Plot the modulated RF voltage over time for a given range of t
    def plot_rf_voltage(t_range, title="RF Voltage Modulation"):
        t_values = np.linspace(t_range[0], t_range[1], 10000)
        
        # Extract the modulated voltage for the first harmonic
        #modulated_voltages = [rf_program(t)[2, 0] for t in t_values]
        harmonic_1 = np.array([first_harmonic_factor*rf_voltage_jump(t,jump_voltage_ratio*rf_voltage_max, start_turn, end_turn) for t in t_values])

        # Plot the results
        plt.figure('modulated_voltages', clear=True)
        plt.plot(t_values, harmonic_1, '--', label = 'voltage jump')

        plt.xlabel("Time (t)")
        plt.ylabel("RF Voltage (V)")
        plt.legend(loc='lower right')
        plt.title(title)
        plt.grid(True)
        plt.show()


    # Plot over two different ranges
    if plot_rf_bucket:
        plot_rf_voltage([0, 2 * np.pi / rev_omega * 606 * 0.5])
    # plot_rf_voltage([0, 0.008074])


    # Creating output folders
    try:
        os.mkdir('results')
    except FileExistsError:
        pass

    try:
        os.mkdir(results_folder)
    except FileExistsError:
        pass

    #Setting up BlonD simulation

    particle_type = Proton()
    momentum = particle_rest_mass * particle_beta * particle_gamma 
    momentum_compaction = 1. / gamma_trans**2    # Momentum compaction

    n_rf_systems = 3
    harmonic_number = [rf_harmonic , 2*rf_harmonic , 3*rf_harmonic ]

    # Simulation
    data_dt = []
    data_dE = []

    ring = Ring(circumference, momentum_compaction,
                    momentum, particle_type)

    n_turns = int(round(time_shortening / ring.t_rev[0]))

    ring = Ring(circumference, momentum_compaction,
                    momentum, particle_type, n_turns)

    rf_program = rf_voltage_jump(ring.cycle_time, jump_voltage_ratio*rf_voltage_max, start_turn, end_turn) 

    phi_program = np.zeros(len(rf_program))
    phi_program_2 = np.ones(len(rf_program)) * np.pi / (2 * rf_harmonic)
    phi_program_3 = np.zeros(len(rf_program))

    rf_params = RFStation(ring, harmonic_number,
                                [first_harmonic_factor * rf_program, second_harmonic_factor * rf_program, third_harmonic_factor * rf_program], 
                                [phi_program, phi_program_2, phi_program_3],
                                n_rf_systems)

    # Beam
    beam = Beam(ring, n_macroparticles, intensity)

    # Profile
    cut_opt = CutOptions(n_slices=n_bins_per_bunch,
                            cut_left=cut_left_factor*rf_params.t_rf[0, 0], cut_right=cut_right_factor*rf_params.t_rf[0, 0],
                            cuts_unit='s')
    profile = Profile(beam, CutOptions=cut_opt)

    # Load Impedance
    if load_impedance:
        frequencyResolution = 44e3  # Hz; 44kHz ~ f_rev

        modelStr = 'futurePostLS2'  # or 'futurePostLS2'

        # create scenario; can be any .yaml file that stores the elements
        impScenario = scenario(modelStr+'_SPS.txt')
        # convert scenario into BLonD model
        impModel = impedance2blond(impScenario.table_impedance)
        # create object to calculate induced voltage via the 'frequency' method
        impFreq = InducedVoltageFreq(beam, profile, impModel.impedanceList,
                                    frequencyResolution)
        longitudinal_intensity = TotalInducedVoltage(
                beam, profile, [impFreq]
            )

        plt.figure('impedance', clear=True)
        plt.grid()
        plt.title(modelStr + ' SPS impedance model')
        plt.xlabel('frequency / GHz')
        plt.ylabel(r'|Z| / M$\Omega$')
        plt.ylim(-0.2,5)
        plt.plot(impFreq.freq/1e9, abs(impFreq.total_impedance)*profile.bin_size/1e6)
        plt.tight_layout()
        if plot_rf_bucket:
            plt.show()
        else:
            plt.close()
        # ax = plt.gca()
        # plt.text(1, 0.9, 'checksum: '+impScenario.checksumStr, horizontalalignment='left',
        #         rotation=-90, size=8,
        #         verticalalignment='top', transform=ax.transAxes)
    else:
        longitudinal_intensity = None

    # RF tracker
    longitudinal_tracker = RingAndRFTracker(rf_params, beam, interpolation=True,
                                                Profile=profile, total_induced_voltage=longitudinal_intensity)
    full_tracker = FullRingAndRF([longitudinal_tracker])

    synch_freq_dist = synchrotron_frequency_distribution(beam, full_tracker)

    distribution_options = {'type': 'binomial', 'exponent': adjusted_exponent,
                            'bunch_length': adjusted_full_bl,
                            'bunch_length_fit': 'full',
                            'density_variable': 'Hamiltonian'}

    match_beam_from_distribution(beam, full_tracker, ring,
                                    distribution_options, n_bunches,
                                    bunch_spacing_buckets,
                                    total_induced_voltage=longitudinal_intensity,
                                    n_iterations=20,
                                    n_points_potential=int(1e3))


    # Saving beam parameters
    profile.track()
    if load_impedance:
        longitudinal_intensity.induced_voltage_sum()  # Update induced voltage

        plot_induced_voltage = False
        if plot_induced_voltage:
            # profile_ps.rms()
            time_array = np.linspace(
                0, ring.t_rev[0], len(longitudinal_intensity.induced_voltage)
            )
            plt.figure("Induced Voltage")
            plt.plot(
                time_array,
                longitudinal_intensity.induced_voltage,
                label="Induced Voltage",
            )
            # plt.plot(time_array , analytical_induced_voltage, '--', label= 'Analytical Induced Voltage') # Analyticaly calculate the induced voltage
            plt.ylabel("Induced voltage [V]")
            plt.xlabel("Time [s]")
            plt.legend(loc="best")
            plt.show()

    # synch_freq_dist2 = synchrotron_frequency_distribution(beam, full_tracker, TotalInducedVoltage=longitudinal_intensity, smoothOption=10)

    fwhm_save = np.zeros((n_bunches, ring.n_turns + 1))
    profile.fwhm()
    fwhm_save[0, 0] = profile.bunchLength

    # gaussian_4sig_save = np.zeros((n_bunches, ring.n_turns + 1))
    # gaussian_4sig_save[0, 0] = gaussian_fit(
    #     profile.bin_centers,
    #     profile.n_macroparticles)[-1] * 4

    # Data matrix for profile evolution
    dataMatrix = np.zeros((int(n_turns/datamatrix_output_step)+1, profile.n_slices))
    dataMatrix[0,:]=np.array(profile.n_macroparticles)

    # Plots
    plots = Plot(ring, rf_params, beam, dt_plt, ring.n_turns,
            cut_left_factor*rf_params.t_rf[0, 0], cut_right_factor*rf_params.t_rf[0, 0], # <----- dt limits of the phase space plot
            E_min, E_max, # <---------------- dE limits of the phase space plot
            show_plots=False,
            separatrix_plot=True)

    # Tracking
    for turn in range(ring.n_turns):
        if turn % 10 == 0:
            print("Turn: ", turn)

        full_tracker.track()
        profile.track()
        beam.losses_longitudinal_cut(0.01*rf_params.t_rf[0, 0], 0.99*rf_params.t_rf[0, 0])
        beam.eliminate_lost_particles()


        if load_impedance:
            longitudinal_intensity.induced_voltage_sum()

        profile.fwhm()
        fwhm_save[0, turn + 1] = profile.bunchLength

        # gaussian_4sig_save[0, turn + 1] = gaussian_fit(
        #     profile.bin_centers,
        #     profile.n_macroparticles)[-1] * 4

        if (turn>0) and (turn % datamatrix_output_step) == 0:
            dataMatrix[int(turn/datamatrix_output_step),:]=np.array(profile.n_macroparticles)
            # dataMatrix_extent = [profile.bin_centers[0]*1e9,
            #             profile.bin_centers[-1]*1e9,
            #             ring.cycle_time[0]*1e3,
            #             ring.cycle_time[::datamatrix_output_step][int(turn/datamatrix_output_step)]*1e3]

            dataMatrix_extent = [profile.bin_centers[0]*1e9,
                        profile.bin_centers[-1]*1e9,
                        0,
                        turn]
            
        if turn == 88:
            uber_plot(profile.bin_centers*1e9, profile.n_macroparticles,
                # figname = 'Bunch profile at turn 200',
                # label='Profile at turn 200',  
                # sorting=False,
                # linestyle='--',
                xlabel = 'Time $\\tau$ [$\\mathrm{ns}$]',
                ylabel = "Number of particles",
                #xlim = (200, 450),
                #ylim = (0, 4),
                # grid = True,
                #savefig = bunch_len_plot_path,
                )
            plt.savefig(results_folder + f'/bunch_profile_turn_88_' + str(scan_parameter) + '.png')

        if plot_turns:
            plots.track()

        if plot_animation:
            if turn%dt_plt == 0:
                data_dt.append(beam.dt*1e9)
                data_dE.append(beam.dE/1e6)

        if plot_save_turns:
            if turn%dt_plt == 0: #or (turn>120 and turn<130):
                plt.figure(f'Bunch distribution turn {turn}')
                plt.clf()
                plt.plot(beam.dt*1e9, beam.dE/1e6, '.')
                plt.xlabel('$\\Delta t$ [ns]')
                plt.ylabel('$\\Delta E$ [MeV]')
                plt.tight_layout()
                plt.savefig(results_folder + '/bunch_distribution_turn_' + str(turn) + '.png')


    # extraction_turn = np.where(
    #     np.nanmean(gaussian_4sig_save, axis=0) ==
    #     np.nanmin(np.nanmean(gaussian_4sig_save, axis=0)))[0]

    print("Initial bunch length: ", fwhm_save[0][0])
    print("Minimum bunch length: ", np.nanmin(fwhm_save))
    print("Bunch length ratio: ", fwhm_save[0][0]/np.nanmin(fwhm_save))

    np.savez(
        results_folder + "/bunch_lengths_" + str(scan_parameter) + ".npz",
        init_bl=fwhm_save[0][0],
        min_bl=np.nanmin(fwhm_save),
        bl_ratio = fwhm_save[0][0]/np.nanmin(fwhm_save),
        fwhm_save=fwhm_save,
        cycle_time=ring.cycle_time
        )


    plt.figure('Profile')
    plt.clf()
    uber_imshow(dataMatrix[:int(turn/datamatrix_output_step),:].T,
                # origin='lower', aspect='auto',
                        extent=dataMatrix_extent,
                        )
    plt.xlabel('Time $\\tau$ [$\\mathrm{ns}$]')
    plt.ylabel('Turn')
    plt.savefig(results_folder+'/dataMatrix' + f'_{scan_parameter}.png')

    # synch_freq_dist3 = synchrotron_frequency_distribution(beam, full_tracker, TotalInducedVoltage=longitudinal_intensity, turn = int(358 - (210 + 8)), smoothOption=10)
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=False)  # Two subplots side by side

    # # First plot
    # ax1.plot(-synch_freq_dist[2][0], synch_freq_dist[0][0], color='blue')
    # ax1.plot(synch_freq_dist[2][1], synch_freq_dist[0][1], label='Initial: No intensity effects', color='blue')
    # ax1.plot(-synch_freq_dist2[2][0], synch_freq_dist2[0][0], color='green')
    # ax1.plot(synch_freq_dist2[2][1], synch_freq_dist2[0][1], label='Initial: With intensity effects', color='green')
    # ax1.set_xlabel('Time [s]')
    # ax1.set_ylabel('Synchrotron frequency [Hz]')
    # ax1.set_title('Initial')
    # ax1.legend()

    # # Second plot
    # #ax2.plot(synch_freq_dist3[2][0], synch_freq_dist3[0][0], color='red')
    # ax2.plot(synch_freq_dist3[2][1], synch_freq_dist3[0][1], label='Final: With intensity effects', color='red')
    # ax2.set_xlabel('Time [s]')
    # ax2.set_ylabel('Synchrotron frequency [Hz]')
    # ax2.set_title('Final')
    # ax2.legend()

    # plt.tight_layout()
    # plt.show()

    if plot_sim_vs_measurement:
        turns = np.arange(len(fwhm_save[0, :])) + 210 #+ 8

        measured_data = np.load(MEASUREMENT_DATA)

        # Extract variables
        turns_measured = measured_data['turns']
        fwhm_values_VJ = measured_data['fwhm_values_VJ']
    else:
        turns = np.arange(len(fwhm_save[0, :]))


    # PLotting results
    uber_plot(turns, fwhm_save[0, :] * 1e9,  
            figname = 'Bunch lengths',
            label='FWHM->4$\\sigma$ (BLonD)',  
            sorting=False,
            linestyle='--',
            xlabel = 'Turn',
            ylabel = "Bunch length [ns]",
            color='black',
            #xlim = (200, 450),
            ylim = (0, 4),
            grid = True,
            #savefig = bunch_len_plot_path,
            )
    if plot_sim_vs_measurement:
        plt.plot(turns_measured, fwhm_values_VJ, label='FWHM->4$\\sigma$ (Measured)', color='tab:orange')
        plt.legend(loc='upper left')
        plt.tight_layout()
        plt.savefig(results_folder + f'/bunch_lengths_sim_vs_measurement_VJ.png')
                    #{jump_length_turns}.png')
        #plt.show()

    else:
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(results_folder + f'/bunch_lengths_{scan_parameter}.png')
        #plt.show()


    # PLotting results
    plt.figure('Bunch distribution')
    plt.clf()
    plt.plot(beam.dt*1e9, beam.dE/1e6, '.')
    plt.xlabel('$\\Delta t$ [ns]')
    plt.ylabel('$\\Delta E$ [MeV]')
    plt.tight_layout()
    plt.savefig(results_folder + '/bunch_distribution.png')

    #Saving results
    # np.savez(results_folder + '/bunch_lengths.npz',
    #          fwhm_save=fwhm_save,
    #          gaussian_4sig_save=gaussian_4sig_save,
    #          cycle_time=ring.cycle_time)

    # np.savez(results_folder + '/bunch_distribution.npz',
    #         beam_dt=beam.dt,
    #         beam_dE=beam.dE)

    plots = False
    if plots:
        plot_phase = False
        nbins = 500

        from mpl_toolkits.axes_grid1 import make_axes_locatable

        from blond.trackers.utilities import separatrix

        if plot_phase:
            x_sep = np.linspace(float(0), float(2*np.pi), 1000)
            y_sep = separatrix(ring, rf_params, (x_sep - rf_params.phi_rf[0][0])/rf_params.omega_rf[0][0])
        else:
            x_sep = np.linspace(float(0), 5, 1000)
            y_sep = separatrix(ring, rf_params, x_sep*1e-9)


        plt.rc('xtick', labelsize=15) 
        plt.rc('ytick', labelsize=15)
        C = np.loadtxt(COLORMAP_FILE)
        cm = mpl.colors.ListedColormap(C)


        fig, ax = plt.subplots(figsize=(6, 6))


        divider = make_axes_locatable(ax)

        ax_histx = divider.append_axes("top", 1.2, pad=0.1, sharex=ax)

        ax_histy = divider.append_axes("right", 1.2, pad=0.1, sharey=ax)

        ax.plot(x_sep,y_sep*1e-9,'r')
        ax.plot(x_sep,-y_sep*1e-9,'r')
        if plot_phase:
            im = ax.hist2d(beam.dt*200e6*np.pi*2,  beam.dE*1e-9, bins=(nbins, nbins),cmap=cm,density=True)
            ax.set_ylabel('$\Delta E$ [GeV]')
            ax.set_xlabel('$\phi$ [rad]')
        else:
            im = ax.hist2d(beam.dt*1e9,  beam.dE*1e-9, bins=(nbins, nbins),cmap=cm,density=True)
            ax.set_ylabel('$\Delta E$ [GeV]')
            ax.set_xlabel('Time [ns]')
        
        ax.set_ylim(-max(y_sep*1e-9), max(y_sep*1e-9))
        if plot_phase:
            ax.set_xlim(0, 2*np.pi)
        else:
            ax.set_xlim(0, 5)


        ax_histx.xaxis.set_tick_params(labelbottom=False)
        ax_histy.yaxis.set_tick_params(labelleft=False)

        if plot_phase:
            ax_histx.hist(beam.dt*200e6*np.pi*2, bins=nbins,histtype='step',density=True,stacked=True)
            ax_histy.hist(beam.dE*1e-9, bins=nbins,histtype='step',density=True,stacked=True,orientation='horizontal')
        else:
            ax_histx.hist(beam.dt*1e9, bins=nbins,histtype='step',density=True,stacked=True)
            ax_histy.hist(beam.dE*1e-9, bins=nbins,histtype='step',density=True,stacked=True,orientation='horizontal')
        plt.savefig(results_folder + '/bunch_distribution_density.png')
        plt.show()

    #Plotting animation
    if plot_animation:
        fig = plt.figure('Animation') 
        
        # marking the x-axis and y-axis 
        axis = plt.axes(xlim=(100, 200),  ylim=(-10, 10), xlabel = '$\\Delta t$ [ns]', ylabel ='$\\Delta E$ [MeV]' ) 
        
        # initializing a line variable 
        scatter_plot, = axis.plot([], [], linestyle="",  marker='.') 
        
        # data which the line will 
        # contain (x, y) 
        def init(): 
            scatter_plot.set_data([], []) 
            return scatter_plot, 
        
        def animate(i): 
            x = data_dt[i]
            y = data_dE[i]
            scatter_plot.set_data(x, y) 
            
            return scatter_plot, 
        
        anim = FuncAnimation(fig, animate, 
                            init_func = init, 
                            frames = len(data_dt), 
                            interval = dt_plt,
                            blit = True) 
        
        anim.save(results_folder +'/bunch_rotation.gif', 
                writer = 'pillow', fps = 15)
        
if __name__ == "__main__":
    run_sim(bunch_length_initial = 1.0e-9)