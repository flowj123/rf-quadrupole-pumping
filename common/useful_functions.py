import os
import numpy as np
import matplotlib.pyplot as plt


def create_results_folder(results_folder):
    distribution_path = results_folder + "/beam_distribution"
    os.makedirs(distribution_path, exist_ok=True)
    return distribution_path

# Define the RF system function
def rf_program_function(t, rf_voltage_scaling, modulation_amplitude, modulation_frequency,  phi=0):
    rf_voltages = rf_voltage_scaling 
    
    modulation = modulation_amplitude*np.cos(2 * np.pi * modulation_frequency * t + phi) + (1 - modulation_amplitude)
    
    # Modulate the voltages
    modulated_voltages = modulation * rf_voltages
    
    return modulated_voltages 

def rf_noise_function(t, rf_voltage_scaling, modulation_amplitude, modulation_frequency,  phi=0):
    rf_voltages = rf_voltage_scaling 
    
    modulation = modulation_amplitude*np.sin(2 * np.pi * modulation_frequency * t + phi) 
    
    # Modulate the voltages
    modulated_voltages = modulation * rf_voltages
    
    return modulated_voltages 

# Plot the modulated RF voltage over time for a given range of t
def plot_rf_voltage(t_range, rf_program, first_harmonic_factor = 1, title="RF Voltage Modulation"):
    t_values = np.linspace(t_range[0], t_range[1], len(rf_program))
    
    # Extract the modulated voltage for the first harmonic
    #modulated_voltages = [rf_program(t)[2, 0] for t in t_values]
    harmonic_1 = first_harmonic_factor*rf_program

    sum_voltage_pos = harmonic_1

    # Plot the results
    plt.figure('modulated_voltages')
    plt.clf()
    plt.plot(t_values, harmonic_1, '--', label = '1st Harmonic')
    plt.plot(t_values, sum_voltage_pos, color = 'black', label = 'Total RF voltage')
    plt.xlabel("Time (t)")
    plt.ylabel("RF Voltage (V)")
    plt.legend(loc='lower right')
    plt.title(title)
    plt.grid(True)
    plt.show()

data_dict = {}
def save_turn_data(turn, beam_dt, beam_dE, data_dict):
    """
    Save the turn number and corresponding (beam.dt, beam.dE) coordinates.

    Parameters:
        turn (int): Current turn number.
        beam_dt (array): Array of time differences for this turn.
        beam_dE (array): Array of energy deviations for this turn.
        data_dict (dict): Dictionary to store turn data, with turn number as keys.
    """
    data_dict[turn] = (beam_dt, beam_dE)

def save_turn_data_npz(turn, beam_dt, beam_dE, folder_path):
    """
    Save the turn number and corresponding (beam.dt, beam.dE) coordinates to a .npz file.

    Parameters:
        turn (int): Current turn number.
        beam_dt (array): Array of time differences for this turn.
        beam_dE (array): Array of energy deviations for this turn.
        folder_path (str): Path to the folder where .npz files will be saved.
    """
    filename = f"{folder_path}/turn_{turn}.npz"
    np.savez(filename, beam_dt=beam_dt, beam_dE=beam_dE)

def plot_waterfall(data_dict, results_folder, num_bins=100000):
    """
    Generate a waterfall plot of the line density in beam.dt over turns.

    Parameters:
        data_dict (dict): Dictionary containing turn data with (beam.dt, beam.dE) pairs.
        num_bins (int): Number of bins for histogramming `beam_dt`.
    """
    import matplotlib as mpl

    turns = sorted(data_dict.keys())
    num_turns = len(turns)

    # Define the range of `dt` values to bin
    dt_min = min(np.min(data_dict[turn][0]) for turn in turns)
    dt_max = max(np.max(data_dict[turn][0]) for turn in turns)
    dt_bins = np.linspace(dt_min, dt_max, num_bins)

    # Initialize a 2D histogram to collect density data
    density_map = np.zeros((num_turns, num_bins - 1))

    # Fill density map with histograms from each turn
    for i, turn in enumerate(turns):
        beam_dt, _ = data_dict[turn]
        density, _ = np.histogram(beam_dt, bins=dt_bins)
        density_map[i, :] = density

    C = np.loadtxt( r'colormap.txt')
    cm = mpl.colors.ListedColormap(C)
    # Plot the waterfall plot
    plt.figure('Waterfall1', figsize=(10, 6))
    plt.clf()
    plt.imshow(density_map, aspect='auto', origin='lower',
               extent=[dt_min, dt_max, turns[0], turns[-1]], 
               cmap=cm)
    plt.colorbar()
    #plt.xlim(2.05e-7, 2.2e-7)
    plt.xlabel('Time (s)')
    plt.ylabel('Turn Number')
    plt.savefig(results_folder + '/waterfall_18b.png')
    plt.show()

def plot_waterfall_from_files(folder_path, results_folder, total_turns, num_bins=100000):
    """
    Generate a waterfall plot of the line density in beam.dt over turns from .npz files.

    Parameters:
        folder_path (str): Path to the folder where .npz files are stored.
        total_turns (int): Total number of turns to load and plot.
        num_bins (int): Number of bins for histogramming `beam_dt`.
    """
    import matplotlib as mpl

    # Initialize density map for the waterfall plot
    density_map = None
    dt_min, dt_max = None, None

    # Iterate through saved files to determine bin limits and load data
    for turn in total_turns:
        filename = f"{folder_path}/turn_{turn}.npz"
        with np.load(filename) as data:
            beam_dt = data['beam_dt']

            # Determine the min and max values for binning
            if dt_min is None or np.min(beam_dt) < dt_min:
                dt_min = np.min(beam_dt)
            if dt_max is None or np.max(beam_dt) > dt_max:
                dt_max = np.max(beam_dt)

    dt_bins = np.linspace(dt_min, dt_max, num_bins)
    density_map = np.zeros((len(total_turns), num_bins - 1))

    # Load data again to populate the density map
    for i, turn in enumerate(total_turns):
        filename = f"{folder_path}/turn_{turn}.npz"
        with np.load(filename) as data:
            beam_dt = data['beam_dt']
            density, _ = np.histogram(beam_dt, bins=dt_bins)
            density_map[i, :] = density

    C = np.loadtxt( r'colormap.txt')
    cm = mpl.colors.ListedColormap(C)
    # Plot the waterfall plot
    plt.figure('Waterfall 2', figsize=(10, 6))
    plt.clf()
    plt.imshow(density_map, aspect='auto', origin='lower',
               extent=[dt_min, dt_max, 0, total_turns[-1]], 
               cmap=cm)
    plt.colorbar()
    #plt.xlim(2.05e-7, 2.2e-7)
    plt.xlabel('Time (s)')
    plt.ylabel('Turn Number')
    plt.savefig(results_folder + '/waterfall_18b.png')
    plt.show()