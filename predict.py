"""Convert the 3 detected shape centers (pixels) to robot mm using mapping.json.
Usage:  python predict.py            (uses the three centers typed below)
        python predict.py 961.9 189.7   (any single pixel point)
"""
import sys
from mapping import load_mapping, pixel_to_robot

CENTERS = {
    "red circle": (961.9, 189.7),
    "green rectangle": (1115.7, 395.6),
    "blue triangle": (978.4, 573.1),
}

m = load_mapping()
if len(sys.argv) == 3:
    CENTERS = {"point": (float(sys.argv[1]), float(sys.argv[2]))}
for name, (u, v) in CENTERS.items():
    x, y = pixel_to_robot(m, u, v)
    print(f"{name:16s} pixel ({u:.1f}, {v:.1f})  ->  robot X = {x:.2f}  Y = {y:.2f} mm")
