# coding: utf-8
import sys
import os

# --- repo bootstrap: make the project root importable from any working dir ---
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from common.paths import results_dir
# --- end bootstrap ---

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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

# BLonD common imports
from blond_common.fitting.profile import gaussian_fit

case_name = 'EiC_quad_pumping'
results_folder = results_dir(case_name)

plot_turns = False
plot_animation = False
plot_save_turns = False
load_impedance = False
rf_pumping_on = False

time_shortening = 9000e-6 #110000e-6 #9000e-6
modulation_parameter = 0.945 # 1 is on resonase, init was 0.945
impScale = 1 #Scaling of the SPS impedance

# Plotting parameters
dt_plt = 200 # <----- Number of turns between phase space plots
E_min = -1.5e10
E_max = 1.5e10

# Cutting parameters
cut_left_factor = 0.05  # 0.36
cut_right_factor = 0.95  # 0.56
plot_factor = 0.0

# Define constants
c0 = 299792458  # Speed of light in vacuum (m/s)
e0 = 1.602176634 * 10**-19  # Elementary charge (C)
m_nucleon = 931.49401372 * 10**6  # Nucleon mass in eV/c^2
m_proton = 938.272081358 * 10**6  # Proton mass in eV/c^2

particle_rest_mass = m_proton  # Proton rest mass in eV/c^2
particle_energy = particle_rest_mass + 600e9  # Particle energy in eV

# EIC parameters
eic_circumference = 3887  # EIC circumference in meters
eic_gamma_trans = 141.421  # Gamma transition factor (dimensionless)
particle_rest_mass = m_proton  # Proton rest mass in eV/c^2
particle_charge = 1  # Proton charge (elementary units)

# EIC machine parameters
eic_machine = np.array([eic_circumference, particle_energy, eic_gamma_trans, particle_rest_mass, particle_charge])
print(eic_machine)

# RF harmonic and voltage
eic_rf_harmonic = 2593 #2600
eic_rf_voltage = 254.099e6  # RF voltage in volts (V)
first_harmonic_factor = 1
second_harmonic_factor = 0.264
third_harmonic_factor = 0.048

# Beam parameters
n_bunches = 1
n_macroparticles_per_bunch = 1e6 #1e6
intensity_per_bunch = 3.0e11
intensity = intensity_per_bunch * n_bunches
n_macroparticles = int(n_macroparticles_per_bunch * n_bunches)
bunch_length_max = 1.2 * 0.08463e-9  # Maximum bunch length
adjusted_4sig = (0.80) * bunch_length_max 
adjusted_full_bl = bunch_length_max 
adjusted_exponent = ((2 * adjusted_full_bl / adjusted_4sig)**2. - 3) / 2. - 0.5
print(adjusted_exponent)

# Profile parameters
n_bins_per_bunch = 2**12
bunch_spacing_buckets = 1

# Calculations
particle_gamma = particle_energy / particle_rest_mass  # Relativistic gamma factor
particle_beta = np.sqrt(1 - 1 / particle_gamma**2)  # Relativistic beta factor

eic_particle_eta = 1 / eic_gamma_trans**2 - 1 / particle_gamma**2  # Slip factor
eic_rev_omega = 2 * np.pi * particle_beta * c0 / eic_circumference  # Revolution frequency in radians per second

# Synchrotron frequency
eic_synchrotron_omega = np.sqrt(
    particle_charge * eic_rf_voltage * eic_rf_harmonic * abs(eic_particle_eta) * eic_rev_omega**2 /
    (2 * np.pi * particle_energy * particle_beta**2)
)

# Bucket height
eic_bucket_height = np.sqrt(
    2 * particle_energy * particle_beta**2 * particle_charge * eic_rf_voltage /
    (np.pi * eic_rf_harmonic * abs(eic_particle_eta))
)

# Bucket area
eic_bucket_area = (
    8 * np.sqrt(2) / (eic_rf_harmonic * eic_rev_omega) *
    np.sqrt(
        particle_energy * particle_beta**2 * particle_charge * eic_rf_voltage /
        (np.pi * eic_rf_harmonic * abs(eic_particle_eta))
    )
)

# Trajectory normalization factor
eic_trajectory_normalization_factor = (
    particle_energy * particle_beta**2 /
    (eic_rf_harmonic * abs(eic_particle_eta) * eic_rev_omega)
)

# Area normalization factor
eic_area_normalization_factor = (
    particle_energy * particle_beta**2 /
    (eic_rf_harmonic**2 * eic_rev_omega**2 * abs(eic_particle_eta))
)

# Output Results
print(f"E_kin = {(particle_energy - particle_rest_mass) / 10**9} GeV")
print(f"E = {particle_energy / 10**9} GeV")
print(f"p = {particle_rest_mass * particle_beta * particle_gamma / 10**9} GeV/c")

print(f"h = {eic_rf_harmonic}")
print(f"f_RF = {eic_rf_harmonic * eic_rev_omega / (2 * np.pi) / 10**6} MHz")
print(f"U_RF = {eic_rf_voltage / 10**3} kV")

print(f"β = {particle_beta}")
print(f"γ = {particle_gamma}")
print(f"η = {eic_particle_eta}")
print(f"f_rev = {eic_rev_omega / (2 * np.pi) * 10**-3} kHz")

print(f"f_s = {eic_synchrotron_omega / (2 * np.pi)} Hz")
print(f"A_B = {eic_bucket_area} eVs")
print(f"ΔE_B = {eic_bucket_height / 10**6} MeV")
print(f"Δp/p_B = {eic_bucket_height / particle_energy / particle_beta**2}")

print(f"Area normalization factor: {eic_area_normalization_factor} eVs/(rad s⁻¹)")
print(f"Trajectory normalization factor: {eic_trajectory_normalization_factor} eV/s⁻¹")


# Constants
eic_rev_omega = 2 * np.pi * particle_beta * c0 / eic_circumference  # Revolution frequency
eic_rf_period = 1 / (eic_rf_harmonic * eic_rev_omega / (2 * np.pi))  # RF period

# Output the RF period and total bunch length
print(f"T_RF = {eic_rf_period * 10**9} ns, total bunch length = {bunch_length_max * 10**9} ns")

# Define normalized voltage and potential as functions
def normalized_voltage(phi):
    return np.sin(phi)

def normalized_potential(phi):
    return 1 - np.cos(phi)

# Constants for the bucket length and bunch length angle
bucket_length = np.pi
bunch_length_angle = bunch_length_max / eic_rf_period * np.pi
print("Bunch length angle = ", bunch_length_angle)

# Set up phi values for the plot
phi_values = np.linspace(-np.pi, np.pi, 1000)

# Define the functions for the plot
def bucket_potential(phi):
    return np.sqrt(2) * np.sqrt(normalized_potential(bucket_length) - normalized_potential(phi))

def bunch_potential(phi):
    return np.sqrt(2) * np.sqrt(normalized_potential(bunch_length_angle) - normalized_potential(phi))

# Generate plot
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

eic_rf_voltage_scaling = 1.003 * 446 * 10**6  # Scaled RF voltage
modulation_frequency = 2 * eic_synchrotron_omega * modulation_parameter  # Modulation frequency

# Define the RF system function
def rf_program(t, phi=0):
    rf_voltages = eic_rf_voltage_scaling #np.array([rf_voltage_scaling, 0.264 * rf_voltage_scaling, 0.048 * rf_voltage_scaling])
    
    if rf_pumping_on:
        modulation = 1 + np.sin(modulation_frequency * t + phi)
        # Modulate the voltages
        modulated_voltages = modulation * rf_voltages

    else:
        modulated_voltages = eic_rf_voltage * (np.sin(t)/np.sin(t))
    
    return modulated_voltages #np.array([rf_harmonics, rf_phases, modulated_voltages])

# Plot the modulated RF voltage over time for a given range of t
def plot_rf_voltage(t_range, title="RF Voltage Modulation"):
    t_values = np.linspace(t_range[0], t_range[1], 10000)
    
    # Extract the modulated voltage for the first harmonic
    #modulated_voltages = [rf_program(t)[2, 0] for t in t_values]
    harmonic_1 = np.array([first_harmonic_factor*rf_program(t) for t in t_values])
    harmonic_2 = np.array([second_harmonic_factor*rf_program(2*t,  np.pi / (2 * eic_rf_harmonic)) for t in t_values])
    harmonic_3 = np.array([third_harmonic_factor*rf_program(3*t) for t in t_values])

    sum_voltage_pos = harmonic_1 + harmonic_2 + harmonic_3

    # Plot the results
    plt.figure('modulated_voltages', clear=True)
    plt.plot(t_values, harmonic_1, '--', label = '1st Harmonic')
    plt.plot(t_values, harmonic_2, '--', label = '2nd Harmonic')
    plt.plot(t_values, harmonic_3, '--', label = '3rd Harmonic')
    plt.plot(t_values, sum_voltage_pos, color = 'black', label = 'Total RF voltage')
    plt.xlabel("Time (t)")
    plt.ylabel("RF Voltage (V)")
    plt.legend(loc='lower right')
    plt.title(title)
    plt.grid(True)
    plt.show()

# Plot over two different ranges
plot_rf_voltage([0, 2 * np.pi / eic_rev_omega * 606])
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
eic_momentum_compaction = 1. / eic_gamma_trans**2    # Momentum compaction

n_rf_systems = 3 
harmonic_number = [eic_rf_harmonic , 2*eic_rf_harmonic , 3*eic_rf_harmonic ]


# Simulation
data_dt = []
data_dE = []

ring = Ring(eic_circumference, eic_momentum_compaction,
                   momentum, particle_type)

n_turns = int(round(time_shortening / ring.t_rev[0]))

ring = Ring(eic_circumference, eic_momentum_compaction,
                   momentum, particle_type, n_turns)

rf_program = rf_program(ring.cycle_time)
phi_program = np.zeros(len(rf_program))
phi_program_2 = np.ones(len(rf_program)) * np.pi / (2 * eic_rf_harmonic)
phi_program_3 = np.zeros(len(rf_program))

rf_params = RFStation(ring, harmonic_number,
                            [rf_program, second_harmonic_factor*rf_program, third_harmonic_factor * rf_program], 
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

    modelStr = 'SPS_for_EiC'  # or 'futurePostLS2'

    # create scenario; can be any .yaml file that stores the elements
    impScenario = scenario(modelStr+'_SPS.txt')
    # convert scenario into BLonD model
    impModel = impedance2blond(impScenario.table_impedance)
    # create object to calculate induced voltage via the 'frequency' method
    impFreq = InducedVoltageFreq(beam, profile, impModel.impedanceList,
                                frequencyResolution)
    impFreq.total_impedance = impScale*impFreq.total_impedance
    longitudinal_intensity = TotalInducedVoltage(
            beam, profile, [impFreq]
        )

    plt.figure('impedance', clear=True)
    plt.grid()
    plt.title(modelStr + ' SPS impedance model')
    plt.xlabel('frequency / GHz')
    plt.ylabel(r'|Z| / M$\Omega$')
    #plt.ylim(-0.2,5)
    plt.plot(impFreq.freq/1e9, abs(impFreq.total_impedance)*profile.bin_size/1e6)
    plt.tight_layout()
    ax = plt.gca()
    # plt.text(1, 0.9, 'checksum: '+impScenario.checksumStr, horizontalalignment='left',
    #         rotation=-90, size=8,
    #         verticalalignment='top', transform=ax.transAxes)
else:
    longitudinal_intensity = None

# RF tracker
longitudinal_tracker = RingAndRFTracker(rf_params, beam, interpolation=True,
                                            Profile=profile, TotalInducedVoltage=longitudinal_intensity)
full_tracker = FullRingAndRF([longitudinal_tracker])


distribution_options = {'type': 'binomial', 'exponent': adjusted_exponent,
                        'bunch_length': adjusted_full_bl,
                        'bunch_length_fit': 'full',
                        'density_variable': 'Hamiltonian'}

match_beam_from_distribution(beam, full_tracker, ring,
                                distribution_options, n_bunches,
                                bunch_spacing_buckets,
                                TotalInducedVoltage=longitudinal_intensity,
                                n_iterations=3,
                                n_points_potential=int(1e4))

# plt.plot(((beam.dt)-np.mean(beam.dt))[::10]*rf_params.omega_rf[0,0], ((beam.dE)-np.mean(beam.dE))[::10], '.')
# plt.show()
# #beam.dt = np.array([((i)-np.mean(beam.dt))*0.5 + np.mean(beam.dt) for i in beam.dt])
# beam.dE = np.array([((i)-np.mean(beam.dE))*0.5 + np.mean(beam.dE) for i in beam.dE])
# plt.plot(((beam.dt)-np.mean(beam.dt))[::10]*rf_params.omega_rf[0,0], ((beam.dE)-np.mean(beam.dE))[::10], '.')
# plt.savefig(results_folder + '/init_bunch_distribution_turn.png')
# plt.show()

# Saving beam parameters
profile.track()
fwhm_save = np.zeros((n_bunches, ring.n_turns + 1))
profile.fwhm()
fwhm_save[0, 0] = profile.bunchLength / 4

rms_save = np.zeros((n_bunches, ring.n_turns + 1))
profile.rms()
rms_save[0, 0] = profile.bunchLength / 4

if load_impedance:
    longitudinal_intensity.induced_voltage_sum()  # Update induced voltage

    plot_induced_voltage = True
    if plot_induced_voltage:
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


# gaussian_4sig_save = np.zeros((n_bunches, ring.n_turns + 1))
# gaussian_4sig_save[0, 0] = gaussian_fit(
#     profile.bin_centers,
#     profile.n_macroparticles)[-1] * 4

# Plots
plots = Plot(ring, rf_params, beam, dt_plt, ring.n_turns,
        (0.0)*rf_params.t_rf[0, 0], (1.0)*rf_params.t_rf[0, 0], #(cut_left_factor - plot_factor)*rf_params.t_rf[0, 0], (cut_right_factor + plot_factor)*rf_params.t_rf[0, 0], # <----- dt limits of the phase space plot
        E_min, E_max, # <---------------- dE limits of the phase space plot
        show_plots=False,
        separatrix_plot=True)

# Tracking
for turn in range(ring.n_turns):
    if turn % dt_plt == 0:
        print("Turn: ", turn)
    full_tracker.track()
    profile.track()

    beam.losses_longitudinal_cut(0.01*rf_params.t_rf[0, 0], 0.99*rf_params.t_rf[0, 0])
    beam.eliminate_lost_particles()

    if load_impedance:
        longitudinal_intensity.induced_voltage_sum()

    profile.fwhm()
    fwhm_save[0, turn + 1] = profile.bunchLength / 4

    profile.rms()
    rms_save[0, turn + 1] = profile.bunchLength / 4

    # gaussian_4sig_save[0, turn + 1] = gaussian_fit(
    #     profile.bin_centers,
    #     profile.n_macroparticles)[-1] * 4

    if plot_turns: # and turn > 619 and turn < 630:
        plots.track() 
        # plt.plot(((beam.dt)-np.mean(beam.dt))[::10]*rf_params.omega_rf[0,0], ((beam.dE)-np.mean(beam.dE))[::10], '.')
        # plt.show()

    if plot_animation:
        if turn % dt_plt == 0: 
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

print('-----------------------------------------------------------------')
print("Initial bunch length FWHM: ", fwhm_save[0][0]*1e12, 'ps ', fwhm_save[0][0] * c0 * 1e3, 'mm')
print("Minimum bunch length FWHM: ", np.nanmin(fwhm_save)*1e12, 'ps ', np.nanmin(fwhm_save) * c0 * 1e3, 'mm')
print("Bunch length ratio: ", fwhm_save[0][0]/np.nanmin(fwhm_save))
print('-----------------------------------------------------------------')
print("Initial bunch length rms: ", rms_save[0][0]*1e12, 'ps ', rms_save[0][0] * c0 * 1e3, 'mm')
print("Minimum bunch length rms: ", np.nanmin(rms_save)*1e12, 'ps ', np.nanmin(rms_save) * c0 * 1e3, 'mm')
print("Bunch length ratio: ", rms_save[0][0]/np.nanmin(rms_save))
print('-----------------------------------------------------------------')

# PLotting results
fig, ax1 = plt.subplots()
ax1.set_xlabel('Turn')
ax1.set_ylabel('Bunch length [mm]')
ax1.plot(fwhm_save[0, :] * c0 * 1e3, linestyle='--', color='tab:blue')
ax1.plot(rms_save[0, :] * c0 * 1e3 , linestyle='--', color='tab:orange')

ax2 = ax1.twinx()

ax2.set_ylabel('Bunch length [ps]')
ax2.plot(fwhm_save[0, :] * 1e12, label='FWHM->1$\\sigma$', color='tab:blue')
ax2.plot(rms_save[0, :] * 1e12, label='rms->1$\\sigma$', color='tab:orange')

lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='best')

fig.tight_layout()
plt.savefig(results_folder + '/bunch_lengths.png')
plt.show()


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

np.savez(results_folder + '/bunch_lengths.npz',
         fwhm_save=fwhm_save,
         cycle_time=ring.cycle_time)

np.savez(results_folder + '/bunch_distribution.npz',
         beam_dt=beam.dt,
         beam_dE=beam.dE)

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