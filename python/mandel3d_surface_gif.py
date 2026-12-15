"""3D Mandelbrot experiment: surface test as an animation. Waves move through the color field.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

The same patch of sine waves as in mandel3d_surface.py, now moving. The patch
stays where it is in the fractal; only the waves travel. Each point of the
surface takes the color of the fractal at the place it passes through.
  - across and along the patch  ->  two directions along the rim of the set
  - height of the wave          ->  distance from the rim
Left: place A. Right: place B. Both are seen from the side.
The script also prints how much the colors change from one frame to the next.
Needs:  pip install numpy matplotlib pillow
"""
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 300        # points per side of the patch
MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
WIDTH = 0.15      # width of the patch in fractal units
TROUGH = 0.30     # distance of the wave troughs from the rim
CREST = -0.04     # distance of the wave crests from the rim; negative dips into the set
FRAMES = 60       # frames for one full round of the waves
FRAME_MS = 70     # time per frame, in milliseconds
COLORS = 64       # colors in the animation; fewer gives a smaller file

# Places on the rim: name, c1 of the cross-section, direction from the axis to the rim in radians.
PLACES = [
    ("place A, c1 = -0.125", -0.125, 0.6),
    ("place B, c1 = -0.5", -0.5, 0.165),
]

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#02122b"),   # deep water
    (0.30, "#07407a"),   # blue
    (0.52, "#0f8a8c"),   # blue-green
    (0.68, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
BACKGROUND = "#02122b"


def escape_value(c1, c2, c3):
    """Smooth escape value for each point; NaN means the point never escaped."""
    shape = c1.shape
    c1, c2, c3 = c1.ravel(), c2.ravel(), c3.ravel()
    value = np.full(c1.size, np.nan)
    index = np.arange(c1.size)          # the points still being iterated
    a = np.zeros(c1.size)
    b = np.zeros(c1.size)
    c = np.zeros(c1.size)
    for i in range(MAX_ITER):
        a, b, c = (a * a - b * b - c * c + c1,
                   2 * a * b - T * c * c + c2,
                   2 * a * c + T * b * c + c3)
        length2 = a * a + b * b + c * c
        gone = length2 > ESCAPE ** 2
        if gone.any():
            # step count, corrected by how far past the escape radius the point landed
            overshoot = np.log2(0.5 * np.log(length2[gone]) / np.log(ESCAPE))
            value[index[gone]] = i + 1 - overshoot
            keep = ~gone
            index, a, b, c, c1, c2, c3 = (v[keep] for v in (index, a, b, c, c1, c2, c3))
        if index.size == 0:
            break
    return value.reshape(shape)


def shade_of(points):
    """Position in the palette, 0..1, for an array of points (..., 3). Inside the set is 1."""
    value = escape_value(points[..., 0], points[..., 1], points[..., 2])
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(300)
    shade = (shade - 0.1) / (0.8 - 0.1)                 # same color range as the water pictures
    return np.clip(np.nan_to_num(shade, nan=1.0), 0, 1)


def find_rim(center, direction):
    """Distance from center to the last point along direction that is still inside the set."""
    low, high = 0.0, 2.0
    for _ in range(40):
        middle = (low + high) / 2
        inside = np.isnan(escape_value(*[np.array([v]) for v in center + middle * direction]))[0]
        low, high = (middle, high) if inside else (low, middle)
    return low


def waves(x, y, t=0.0):
    """Height of the surface, between -1 and 1. x and y run from 0 to 1 over the patch."""
    return (np.sin(2 * np.pi * (3 * x + 0.6 * y) - t)
            + 0.6 * np.sin(2 * np.pi * (5.3 * x - 2.1 * y) - 2 * t + 1)
            + 0.35 * np.sin(2 * np.pi * (1.2 * x + 7.9 * y) - 3 * t + 2)) / 1.95


def side_view(colors, height, lift=0.10, tilt=0.55):
    """The colored surface seen from the side and a little from above. Far rows are drawn first."""
    size = len(height)
    rows = int(size * tilt + size * lift + 20)
    image = np.empty((rows, size, 3))
    image[:] = to_rgb(BACKGROUND)
    columns = np.arange(size)
    for r in range(size - 1, -1, -1):
        top = (rows - 10 - r * tilt - (height[r] + 1) / 2 * lift * size).astype(int)
        for k in range(8):
            image[np.clip(top + k, 0, rows - 1), columns] = colors[r]
    return image


water = LinearSegmentedColormap.from_list("water", PALETTE)
x, y = np.meshgrid(np.linspace(0, 1, SIZE), np.linspace(0, 1, SIZE))

# Where each place is, and the three directions of its patch.
frames_of = []
for place, c1, angle in PLACES:
    outward = np.array([0.0, np.cos(angle), np.sin(angle)])     # away from the set
    around = np.array([0.0, -outward[2], outward[1]])           # along the rim, around the axis
    along = np.array([1.0, 0.0, 0.0])                           # along the rim, along the axis
    center = np.array([c1, 0.0, 0.0])
    rim = center + find_rim(center, outward) * outward
    flat = rim + WIDTH * ((x - 0.5)[..., None] * around + (y - 0.5)[..., None] * along)
    frames_of.append((place, flat, outward))

frames = []
changes = {place: [] for place, _, _ in PLACES}
previous = {}
for t in np.linspace(0, 2 * np.pi, FRAMES, endpoint=False):
    height = waves(x, y, t)
    distance = TROUGH + (CREST - TROUGH) * (height + 1) / 2
    views = []
    for place, flat, outward in frames_of:
        shade = shade_of(flat + distance[..., None] * outward)
        if place in previous:
            changes[place].append(np.abs(shade - previous[place]))
        previous[place] = shade
        views.append(side_view(water(shade)[..., :3], height))
    gap = np.empty((views[0].shape[0], 12, 3))
    gap[:] = to_rgb(BACKGROUND)
    picture = np.concatenate([views[0], gap, views[1]], axis=1)
    frames.append(Image.fromarray((picture * 255).astype(np.uint8)))

# How steady are the colors? Change of the color position (0..1) of a point from frame to frame.
print("Color change of a point between two frames (the whole palette is 1):")
for place, change in changes.items():
    change = np.array(change)
    print(f"  {place:<22} half of the points change less than {np.median(change):.3f},"
          f"  more than 0.2: {100 * (change > 0.2).mean():.1f}% of the points")

frames = [f.quantize(colors=COLORS, dither=Image.Dither.NONE) for f in frames]
OUTPUT.mkdir(exist_ok=True)
frames[0].save(OUTPUT / "mandel3d_surface.gif", save_all=True, append_images=frames[1:],
               duration=FRAME_MS, loop=0)
print("Saved", OUTPUT / "mandel3d_surface.gif")
