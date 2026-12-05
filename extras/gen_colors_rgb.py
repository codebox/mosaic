from PIL import Image
import os

# Creates a palette of small 32x32px PNG images.

output_dir = "output_images"
os.makedirs(output_dir, exist_ok=True)

# Define the equally spaced RGB levels for the palette combinations
nLevels = 10
step = 255.0/(nLevels-1)
levels = [int(i * step) for i in range(nLevels)]

# Generate and save the images
for r in levels:
    for g in levels:
        for b in levels:
            img = Image.new("RGB", (32, 32), (r, g, b))
            hex_color = f"{r:02x}{g:02x}{b:02x}"
            img.save(os.path.join(output_dir, f"{hex_color}.png"))

print(f"Image generation complete; saved to {output_dir}")
