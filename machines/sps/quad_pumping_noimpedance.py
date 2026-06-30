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
from blond.trackers.tracker import RingAndRFTracker, FullRingAndRF
from blond.beam.distributions_multibunch import match_beam_from_distribution
from blond.plots.plot import Plot

# BLonD common imports
from blond_common.fitting.profile import gaussian_fit

case_name = 'SPS_quad_pumping_noImpedance'
results_folder = results_dir(case_name)

plot_turns = False
plot_animation = False
plot_save_turns = False

modulation_parameter = 0.80 #0.8 # init was 0.945
time_shortening = 8000e-6

# Plotting parameters
dt_plt = 5 # <----- Number of turns between phase space plots
E_min = -1e9
E_max = 1e9

# Cutting parameters
cut_left_factor = 0.05
cut_right_factor = 0.95

# Define constants
c0 = 299792458  # Speed of light in vacuum (m/s)
e0 = 1.602176634 * 10**-19  # Elementary charge (C)
m_nucleon = 931.49401372 * 10**6  # Nucleon mass in eV/c^2
m_proton = 938.272081358 * 10**6  # Proton mass in eV/c^2

particle_rest_mass = m_proton  # Proton rest mass in eV/c^2
particle_energy = particle_rest_mass + 400e9  # Particle energy in eV

# Machine parameters
circumference = 6911.5  # EIC circumference in meters
gamma_trans = 18  # Gamma transition factor (dimensionless)
particle_rest_mass = m_proton  # Proton rest mass in eV/c^2
particle_charge = 1  # Proton charge (elementary units)

# EIC machine parameters
machine = np.array([circumference, particle_energy, gamma_trans, particle_rest_mass, particle_charge])
print(machine)

# RF harmonic and voltage
rf_harmonic = 4620 #2600 #
rf_voltage = 0.5 * 15e6 #254e6  # RF voltage in volts (V) 7.5e6 # [V]
first_harmonic_factor = 1
second_harmonic_factor = 0.264
third_harmonic_factor = 0.048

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
bunch_length_max = 1.3e-9  # Maximum bunch length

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

rf_voltage_scaling = rf_voltage #15e6 #0.5*1.003 * 446 * 10**6  # Scaled RF voltage
modulation_frequency = 2 * synchrotron_omega * modulation_parameter  # Modulation frequency

# Define the RF system function
def rf_program(t):
    rf_voltages = rf_voltage_scaling #np.array([rf_voltage_scaling, 0.264 * rf_voltage_scaling, 0.048 * rf_voltage_scaling])
    
    modulation = 1 + np.sin(modulation_frequency * t)
    
    # Modulate the voltages
    modulated_voltages = modulation * rf_voltages
    
    return modulated_voltages #np.array([rf_harmonics, rf_phases, modulated_voltages])

def rf_program_multi(t):
    rf_harmonics = np.array([rf_harmonic, 2 * rf_harmonic, 3 * rf_harmonic])
    rf_phases = np.array([0, np.pi / (2 * rf_harmonic), 0])
    rf_voltages = np.array([first_harmonic_factor * rf_voltage_scaling, second_harmonic_factor * rf_voltage_scaling, third_harmonic_factor * rf_voltage_scaling])
    
    modulation = 1 + np.sin(modulation_frequency * t)
    
    # Modulate the voltages
    modulated_voltages = modulation * rf_voltages
    
    return modulated_voltages #np.array([rf_harmonics, rf_phases, modulated_voltages])

# Plot the modulated RF voltage over time for a given range of t
def plot_rf_voltage(t_range, title="RF Voltage Modulation"):
    t_values = np.linspace(t_range[0], t_range[1], 1000)
    
    # Extract the modulated voltage for the first harmonic
    #modulated_voltages = [rf_program(t)[2, 0] for t in t_values]
    modulated_voltages = [rf_program_multi(t) for t in t_values]
    
    # Plot the results
    plt.plot(t_values, modulated_voltages)
    plt.xlabel("Time (t)")
    plt.ylabel("RF Voltage (V)")
    plt.title(title)
    plt.grid(True)
    plt.show()

# Plot over two different ranges
plot_rf_voltage([0, 2 * np.pi / rev_omega * 606])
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

# Beam parameters
n_bunches = 1
n_macroparticles_per_bunch = 1e6 #1e6
intensity_per_bunch = 1.0e11
intensity = intensity_per_bunch * n_bunches
n_macroparticles = int(n_macroparticles_per_bunch * n_bunches)
adjusted_4sig = (11.4e-9/14.6e-9) * bunch_length_max
adjusted_full_bl = bunch_length_max
adjusted_exponent = ((2 * adjusted_full_bl / adjusted_4sig)**2. - 3) / 2. - 0.5

# Profile parameters
n_bins_per_bunch = 2**10
bunch_spacing_buckets = 1


# Simulation
data_dt = []
data_dE = []

ring = Ring(circumference, momentum_compaction,
                   momentum, particle_type)

n_turns = int(round(time_shortening / ring.t_rev[0]))

ring = Ring(circumference, momentum_compaction,
                   momentum, particle_type, n_turns)

rf_program = rf_program(ring.cycle_time)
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


# RF tracker
longitudinal_tracker = RingAndRFTracker(rf_params, beam, interpolation=False,
                                            Profile=profile, TotalInducedVoltage=None)
full_tracker = FullRingAndRF([longitudinal_tracker])


distribution_options = {'type': 'binomial', 'exponent': adjusted_exponent,
                        'bunch_length': adjusted_full_bl,
                        'bunch_length_fit': 'full',
                        'density_variable': 'Hamiltonian'}

match_beam_from_distribution(beam, full_tracker, ring,
                                distribution_options, n_bunches,
                                bunch_spacing_buckets,
                                TotalInducedVoltage=None,
                                n_iterations=1,
                                n_points_potential=int(1e4))


# Saving beam parameters
profile.track()
fwhm_save = np.zeros((n_bunches, ring.n_turns + 1))
profile.fwhm()
fwhm_save[0, 0] = profile.bunchLength

# gaussian_4sig_save = np.zeros((n_bunches, ring.n_turns + 1))
# gaussian_4sig_save[0, 0] = gaussian_fit(
#     profile.bin_centers,
#     profile.n_macroparticles)[-1] * 4

# Plots
plots = Plot(ring, rf_params, beam, dt_plt, ring.n_turns,
        cut_left_factor*rf_params.t_rf[0, 0], cut_right_factor*rf_params.t_rf[0, 0], # <----- dt limits of the phase space plot
        E_min, E_max, # <---------------- dE limits of the phase space plot
        show_plots=False,
        separatrix_plot=True)

# Tracking
for turn in range(ring.n_turns):

    full_tracker.track()
    profile.track()

    profile.fwhm()
    fwhm_save[0, turn + 1] = profile.bunchLength

    # gaussian_4sig_save[0, turn + 1] = gaussian_fit(
    #     profile.bin_centers,
    #     profile.n_macroparticles)[-1] * 4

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

# PLotting results
plt.figure('Bunch lengths')
plt.clf()
plt.plot(fwhm_save[0, :] * 1e9, label='FWHM->4$\\sigma$')
# plt.plot(gaussian_4sig_save[0, :] * 1e9, label='Gaussian fit 4$\\sigma$')
plt.xlabel('Turn')
plt.ylabel('Bunch length [ns]')
plt.legend(loc='best')
plt.tight_layout()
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