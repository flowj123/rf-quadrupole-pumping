import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]

# Directory containing the images (anchored to the repo root)
image_dir = str(_ROOT / 'fig_no_pumping_3e11')

# Create a list of image filenames
image_files = [f'long_distr_{i}.png' for i in range(0, 8400, 200)]

# Ensure all the images exist
image_files = [os.path.join(image_dir, f) for f in image_files if os.path.isfile(os.path.join(image_dir, f))]

# Create a figure and axis
fig, ax = plt.subplots()

# Remove axes
ax.axis('off')

# Load the first image to get the dimensions
first_image = Image.open(image_files[0])
im = ax.imshow(first_image, aspect='auto')

def update(frame):
    """Update the image for the animation."""
    image = Image.open(frame)
    im.set_array(image)
    return [im]

# Create the animation
ani = animation.FuncAnimation(fig, update, frames=image_files, blit=True, repeat=True)
plt.tight_layout()
# Save the animation as a high-quality GIF
annimation_name = 'Quad_pumping_' + image_dir + '.gif'
ani.save(annimation_name, writer='pillow', fps=3, dpi=400)

plt.show()



