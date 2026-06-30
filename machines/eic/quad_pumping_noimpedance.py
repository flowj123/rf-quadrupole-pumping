# coding: utf-8
import sys
import os

# --- repo bootstrap: make the project root importable from any working dir ---
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from common.paths import results_dir, COLORMAP_FILE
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

sim_setup = 'quad_pumping'  # 'quad_pumping' or 'voltage_jump'
case_name = f'EiC_{sim_setup}_bl_scan'
results_folder = results_dir(case_name)

plot_turns = False
plot_animation = False
plot_save_turns = False
plot_save_turns_density = False
show_plots = True

time_shortening = 8500e-6
modulation_parameter = 0.945 # 1 is on resonace, init was 0.945
start_turn = 10
jump_length_turns = 150 #160
end_turn = start_turn + jump_length_turns
jump_voltage_ratio = 0.0 #0.1

if sim_setup == 'quad_pumping':
    scan_parameter = modulation_parameter
elif sim_setup == 'voltage_jump':
    scan_parameter = jump_length_turns

# Plotting parameters
dt_plt = 10 # <----- Number of turns between phase space plots
E_min = -1.5e10
E_max = 1.5e10

datamatrix_output_step = 1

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
#print(eic_machine)

# RF harmonic and voltage
eic_rf_harmonic = 2600
eic_rf_voltage = 254e6  # RF voltage in volts (V)
first_harmonic_factor = 1
second_harmonic_factor = 0.264
third_harmonic_factor = 0.048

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
bunch_length_max = 2* 1.2 * 0.08463e-9  # Maximum bunch length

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

if show_plots:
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
rf_voltage_max = eic_rf_voltage_scaling * 2  # Maximum RF voltage during modulation

# Define the RF system function
def rf_program(t):
    rf_harmonics = eic_rf_harmonic #np.array([eic_rf_harmonic, 2 * eic_rf_harmonic, 3 * eic_rf_harmonic])
    rf_phases = 0 #np.array([0, np.pi / (2 * eic_rf_harmonic), 0])
    rf_voltages = eic_rf_voltage_scaling #np.array([eic_rf_voltage_scaling, 0.264 * eic_rf_voltage_scaling, 0.048 * eic_rf_voltage_scaling])
    
    modulation = 1 + np.sin(modulation_frequency * t)
    
    # Modulate the voltages
    modulated_voltages = modulation * rf_voltages
    
    return modulated_voltages #np.array([rf_harmonics, rf_phases, modulated_voltages])

def rf_program_multi(t):
    rf_harmonics = np.array([eic_rf_harmonic, 2 * eic_rf_harmonic, 3 * eic_rf_harmonic])
    rf_phases = np.array([0, np.pi / (2 * eic_rf_harmonic), 0])
    rf_voltages = np.array([first_harmonic_factor * eic_rf_voltage_scaling, second_harmonic_factor * eic_rf_voltage_scaling, third_harmonic_factor * eic_rf_voltage_scaling])
    
    modulation = 1 + np.sin(modulation_frequency * t)
    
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
    start_time = start_turn / (eic_rev_omega / (2 * np.pi))
    end_time = end_turn / (eic_rev_omega / (2 * np.pi))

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
    t_values = np.linspace(t_range[0], t_range[1], 1000)
    
    # Extract the modulated voltage for the first harmonic
    #modulated_voltages = [rf_program(t)[2, 0] for t in t_values]
    if sim_setup == 'voltage_jump':
        modulated_voltages = np.array([first_harmonic_factor*rf_voltage_jump(t,jump_voltage_ratio*rf_voltage_max, start_turn, end_turn) for t in t_values])

    elif sim_setup == 'quad_pumping':
        modulated_voltages = [rf_program_multi(t)[0] for t in t_values]
    
    # Plot the results
    plt.plot(t_values, modulated_voltages)
    plt.xlabel("Time (t)")
    plt.ylabel("RF Voltage (V)")
    plt.title(title)
    plt.grid(True)
    plt.show()

if show_plots:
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
eic_circumference = 3887  # EIC circumference in meters
eic_gamma_trans = 141.421  # Gamma transition factor (dimensionless)
eic_momentum_compaction = 1. / eic_gamma_trans**2    # Momentum compaction

n_rf_systems = 3
if n_rf_systems == 1:
    harmonic_number = [eic_rf_harmonic ]
elif n_rf_systems == 3: 
    harmonic_number = [eic_rf_harmonic , 2*eic_rf_harmonic , 3*eic_rf_harmonic ]
else:
    raise ValueError("n_rf_systems must be 1 or 3")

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
n_bins_per_bunch_eic = 2**10
bunch_spacing_buckets_eic = 1


# Simulation
data_dt = []
data_dE = []

ring_eic = Ring(eic_circumference, eic_momentum_compaction,
                   momentum, particle_type)

n_turns_eic = int(round(time_shortening / ring_eic.t_rev[0]))

ring_eic = Ring(eic_circumference, eic_momentum_compaction,
                   momentum, particle_type, n_turns_eic)

if sim_setup == 'voltage_jump':
    rf_program_eic = rf_voltage_jump(ring_eic.cycle_time, jump_voltage_ratio*rf_voltage_max, start_turn, end_turn) 
elif sim_setup == 'quad_pumping':
    rf_program_eic = rf_program(ring_eic.cycle_time)
phi_program_eic = np.zeros(len(rf_program_eic))
phi_program_2 = np.ones(len(rf_program_eic)) * np.pi / (2 * eic_rf_harmonic)
phi_program_3 = np.zeros(len(rf_program_eic))

if n_rf_systems == 1:
    rf_params_eic = RFStation(ring_eic, harmonic_number,
                            [rf_program_eic], 
                            [phi_program_eic], 
                            n_rf_systems)
elif n_rf_systems == 3:
    rf_params_eic = RFStation(ring_eic, harmonic_number,
                                [rf_program_eic, second_harmonic_factor*rf_program_eic, third_harmonic_factor * rf_program_eic], 
                                [phi_program_eic, phi_program_2, phi_program_3], 
                                n_rf_systems)

# Beam
beam_eic = Beam(ring_eic, n_macroparticles, intensity)

# Profile
cut_opt = CutOptions(n_slices=n_bins_per_bunch_eic,
                        cut_left=0.45*rf_params_eic.t_rf[0, 0], cut_right=0.55*rf_params_eic.t_rf[0, 0],
                        cuts_unit='s')
profile_eic = Profile(beam_eic, CutOptions=cut_opt)


# RF tracker
longitudinal_tracker_eic = RingAndRFTracker(rf_params_eic, beam_eic, interpolation=False,
                                            Profile=profile_eic, TotalInducedVoltage=None)
full_tracker_eic = FullRingAndRF([longitudinal_tracker_eic])


distribution_options = {'type': 'binomial', 'exponent': adjusted_exponent,
                        'bunch_length': adjusted_full_bl,
                        'bunch_length_fit': 'full',
                        'density_variable': 'Hamiltonian'}

match_beam_from_distribution(beam_eic, full_tracker_eic, ring_eic,
                                distribution_options, n_bunches,
                                bunch_spacing_buckets_eic,
                                TotalInducedVoltage=None,
                                n_iterations=7,
                                n_points_potential=int(1e4))


# Saving beam parameters
profile_eic.track()
fwhm_save = np.zeros((n_bunches, ring_eic.n_turns + 1))
profile_eic.fwhm()
fwhm_save[0, 0] = profile_eic.bunchLength

gaussian_4sig_save = np.zeros((n_bunches, ring_eic.n_turns + 1))
gaussian_4sig_save[0, 0] = gaussian_fit(
    profile_eic.bin_centers,
    profile_eic.n_macroparticles)[-1] * 4

# Data matrix for profile evolution
dataMatrix = np.zeros((int(n_turns_eic/datamatrix_output_step)+1, profile_eic.n_slices))
dataMatrix[0,:]=np.array(profile_eic.n_macroparticles)

# Plots
plots = Plot(ring_eic, rf_params_eic, beam_eic, dt_plt, ring_eic.n_turns,
        0.45*rf_params_eic.t_rf[0, 0], 0.55*rf_params_eic.t_rf[0, 0], # <----- dt limits of the phase space plot
        E_min, E_max, # <---------------- dE limits of the phase space plot
        show_plots=False,
        separatrix_plot=True)

# Tracking
for turn in range(ring_eic.n_turns):

    full_tracker_eic.track()
    profile_eic.track()

    profile_eic.fwhm()
    fwhm_save[0, turn + 1] = profile_eic.bunchLength

    gaussian_4sig_save[0, turn + 1] = gaussian_fit(
        profile_eic.bin_centers,
        profile_eic.n_macroparticles)[-1] * 4
    
    if (turn>0) and (turn % datamatrix_output_step) == 0:
        dataMatrix[int(turn/datamatrix_output_step),:]=np.array(profile_eic.n_macroparticles)
        # dataMatrix_extent = [profile.bin_centers[0]*1e9,
        #             profile.bin_centers[-1]*1e9,
        #             ring.cycle_time[0]*1e3,
        #             ring.cycle_time[::datamatrix_output_step][int(turn/datamatrix_output_step)]*1e3]

        # dataMatrix_extent = [profile_eic.bin_centers[0]*1e9,
        #             profile_eic.bin_centers[-1]*1e9,
        #             0,
        #             turn]
        
        dataMatrix_extent = [0,
            eic_rf_period*1e9,
            0,
            turn]

    if plot_turns and turn > 590:
        plots.track() 

    if plot_animation:
        if turn%dt_plt == 0: 
            data_dt.append(beam_eic.dt*1e9)
            data_dE.append(beam_eic.dE/1e6)

    if plot_save_turns:
        if turn%dt_plt == 0: #or (turn>120 and turn<130):
            plt.figure(f'Bunch distribution turn {turn}')
            plt.clf()
            plt.plot(beam_eic.dt*1e9, beam_eic.dE/1e6, '.')
            plt.xlabel('$\\Delta t$ [ns]')
            plt.ylabel('$\\Delta E$ [MeV]')
            plt.tight_layout()
            plt.savefig(results_folder + '/bunch_distribution_turn_' + str(turn) + '.png')
    if plot_save_turns_density:
        #if turn%dt_plt == 0:
        if turn == 620:
            plot_phase = False
            nbins = 300

            import matplotlib.pyplot as plt
            import matplotlib as mpl
            from mpl_toolkits.axes_grid1 import make_axes_locatable

            from blond.trackers.utilities import separatrix
            plt.figure(f'Bunch distribution turn {turn}')
            plt.clf()
            if plot_phase:
                x_sep = np.linspace(float(0), float(2*np.pi), 1000)
                y_sep = separatrix(ring_eic, rf_params_eic, (x_sep - rf_params_eic.phi_rf[0][0])/rf_params_eic.omega_rf[0][0])
            else:
                x_sep = np.linspace(float(0), 5, 1000)
                y_sep = separatrix(ring_eic, rf_params_eic, x_sep*1e-9)


            plt.rc('xtick', labelsize=15) 
            plt.rc('ytick', labelsize=15)
            C = np.loadtxt(COLORMAP_FILE)
            cm = mpl.colors.ListedColormap(C)

            #fig, ax = plt.subplots(figsize=(7.5, 3.5))
            fig, ax = plt.subplots(figsize=(6, 6))

            divider = make_axes_locatable(ax)

            #ax_histx = divider.append_axes("top", 1.2, pad=0.1, sharex=ax)

            #ax_histy = divider.append_axes("right", 1.2, pad=0.1, sharey=ax)

            ax.plot(x_sep,y_sep*1e-9,'r')
            ax.plot(x_sep,-y_sep*1e-9,'r')
            if plot_phase:
                im = ax.hist2d(beam_eic.dt*200e6*np.pi*2,  beam_eic.dE*1e-9, bins=(nbins, nbins),cmap=cm,density=True)
                ax.set_ylabel(r'$\Delta E$ [GeV]')
                ax.set_xlabel(r'$\phi$ [rad]')
            else:
                im = ax.hist2d(beam_eic.dt*1e9,  beam_eic.dE*1e-9, bins=(nbins, nbins),cmap=cm,density=True)
                ax.set_ylabel(r'$\Delta E$ [GeV]')
                ax.set_xlabel(r'Time [ns]')
            
            if plot_phase:
                ax.set_xlim(0, 2*np.pi)
            else:
                ax.set_xlim(0, 5)

            #ax.set_ylim(-max(y_sep*1e-9), max(y_sep*1e-9))
            ax.set_xlim(2, 3)
            ax.set_ylim(-15, 15)


            #ax_histx.xaxis.set_tick_params(labelbottom=False)
            #ax_histy.yaxis.set_tick_params(labelleft=False)

            # if plot_phase:
            #     ax_histx.hist(beam_eic.dt*200e6*np.pi*2, bins=nbins,histtype='step',density=True,stacked=True)
            #     ax_histy.hist(beam_eic.dE*1e-9, bins=nbins,histtype='step',density=True,stacked=True,orientation='horizontal')
            # else:
            #     ax_histx.hist(beam_eic.dt*1e9, bins=nbins,histtype='step',density=True,stacked=True)
            #     ax_histy.hist(beam_eic.dE*1e-9, bins=nbins,histtype='step',density=True,stacked=True,orientation='horizontal')
            plt.tight_layout()
            plt.savefig(results_folder + '/bunch_distribution_density_poster_turn_' + str(turn) + '.png')
            if show_plots:
                plt.show()
            


extraction_turn = np.where(
    np.nanmean(gaussian_4sig_save, axis=0) ==
    np.nanmin(np.nanmean(gaussian_4sig_save, axis=0)))[0]

print("Initial bunch length: ", fwhm_save[0][0])
print("Minimum bunch length: ", np.nanmin(fwhm_save))
print("Bunch length ratio: ", fwhm_save[0][0]/np.nanmin(fwhm_save))

# PLotting results
plt.figure('Bunch lengths')
plt.clf()
plt.plot(fwhm_save[0, :] * 1e9, label='FWHM->4$\\sigma$')
plt.plot(gaussian_4sig_save[0, :] * 1e9, label='Gaussian fit 4$\\sigma$')
plt.xlabel('Turn')
plt.ylabel('Bunch length [ns]')
plt.legend(loc='best')
plt.tight_layout()
plt.savefig(results_folder + f'/bunch_lengths_{scan_parameter}.png')
if show_plots:
    plt.show()

plt.figure('Profile')
plt.clf()
uber_imshow(dataMatrix[:int(turn/datamatrix_output_step),:].T,
            # origin='lower', aspect='auto',
                    extent=dataMatrix_extent,
                    )
plt.xlabel('Time $\\tau$ [$\\mathrm{ns}$]')
plt.ylabel('Turn')
plt.savefig(results_folder+'/dataMatrix' + f'_{scan_parameter}.png')

# PLotting results
plt.figure('Bunch distribution')
plt.clf()
plt.plot(beam_eic.dt*1e9, beam_eic.dE/1e6, '.')
plt.xlabel('$\\Delta t$ [ns]')
plt.ylabel('$\\Delta E$ [MeV]')
plt.tight_layout()
plt.savefig(results_folder + '/bunch_distribution.png')

#Saving results
np.savez(results_folder + f'/bunch_lengths_{scan_parameter}.npz',
         fwhm_save=fwhm_save,
         gaussian_4sig_save=gaussian_4sig_save,
         cycle_time=ring_eic.cycle_time)

np.savez(results_folder + '/bunch_distribution.npz',
         beam_dt=beam_eic.dt,
         beam_dE=beam_eic.dE)

#Plotting animation
if plot_animation:
    fig = plt.figure('Animation') 
    
    # marking the x-axis and y-axis 
    axis = plt.axes( xlabel = '$\\Delta t$ [ns]', ylabel ='$\\Delta E$ [MeV]' ) 
    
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
