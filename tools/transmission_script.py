import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

# Load the .npz file (written by machines/ps/rf_modulation_impedance.py)
data = np.load(str(_ROOT / 'results' / 'PS_impedance' / 'transmission.npz'))

# Print the names of the arrays in the file
print("Arrays in the file:", data.files)

# Iterate over each array and print its content
for array_name in data.files:
    print(f"\nContent of array '{array_name}':")
    print(data[array_name])