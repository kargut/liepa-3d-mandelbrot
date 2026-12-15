"""3D Mandelbrot experiment: surface test, the cost. How cheap can the color of a surface be?

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

The surface is the patch of sine waves from mandel3d_surface.py, at place A,
with crests that dip 0.04 into the set. Three questions:
  1. How many steps does a point of the surface really need?
  2. How does the picture change when the steps are limited to 100, 50, 30, 20, 10?
  3. How does it change when the colors are computed once on a 3D grid, and the
     surface only looks them up (with a blend between the 8 nearest grid values)?
The full computation with MAX_ITER steps is the reference for 2 and 3.
The script prints the numbers and saves five of the pictures side by side.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 240        # points per side of the patch
MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
C1 = -0.125       # place A: the cross-section ...
ANGLE = 0.6       # ... and the direction from the axis to the rim, in radians
WIDTH = 0.15      # width of the patch in fractal units
TROUGH = 0.30     # distance of the wave troughs from the rim
CREST = -0.04     # distance of the wave crests from the rim; negative dips into the set
LIMITS = [100, 50, 30, 20, 10]                    # step limits to try
GRIDS = [(32, 16), (64, 32), (128, 64)]           # grid points: along each side of the patch, across the height
VISIBLE = 0.05    # a color position (0..1) that is off by more than this counts as "visibly off"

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


def shade_of(points, limit=MAX_ITER):
    """Position in the palette, 0..1, for an array of points (..., 3), and the steps each point took.

    A point that has not escaped after `limit` steps counts as inside the set: position 1.
    """
    shape = points.shape[:-1]
    c1, c2, c3 = (points[..., k].ravel() for k in range(3))
    value = np.full(c1.size, np.nan)
    steps = np.full(c1.size, limit)
    index = np.arange(c1.size)          # the points still being iterated
    a = np.zeros(c1.size)
    b = np.zeros(c1.size)
    c = np.zeros(c1.size)
    for i in range(limit):
        a, b, c = (a * a - b * b - c * c + c1,
                   2 * a * b - T * c * c + c2,
                   2 * a * c + T * b * c + c3)
        length2 = a * a + b * b + c * c
        gone = length2 > ESCAPE ** 2
        if gone.any():
            overshoot = np.log2(0.5 * np.log(length2[gone]) / np.log(ESCAPE))
            value[index[gone]] = i + 1 - overshoot
            steps[index[gone]] = i + 1
            keep = ~gone
            index, a, b, c, c1, c2, c3 = (v[keep] for v in (index, a, b, c, c1, c2, c3))
        if index.size == 0:
            break
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(300)
    shade = (shade - 0.1) / (0.8 - 0.1)                 # same color range as the water pictures
    shade = np.clip(np.nan_to_num(shade, nan=1.0), 0, 1)
    return shade.reshape(shape), steps.reshape(shape)


def waves(x, y, t=0.0):
    """Height of the surface, between -1 and 1. x and y run from 0 to 1 over the patch."""
    return (np.sin(2 * np.pi * (3 * x + 0.6 * y) - t)
            + 0.6 * np.sin(2 * np.pi * (5.3 * x - 2.1 * y) - 2 * t + 1)
            + 0.35 * np.sin(2 * np.pi * (1.2 * x + 7.9 * y) - 3 * t + 2)) / 1.95


def compare(shade):
    """Difference to the reference: the mean, and the share of points that are visibly off."""
    off = np.abs(shade - reference)
    return off.mean(), 100 * (off > VISIBLE).mean()


outward = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])     # away from the set
around = np.array([0.0, -outward[2], outward[1]])           # along the rim, around the axis
along = np.array([1.0, 0.0, 0.0])                           # along the rim, along the axis
center = np.array([C1, 0.0, 0.0])

# Find the rim: the last point along the direction that is still inside.
low, high = 0.0, 2.0
for _ in range(40):
    middle = (low + high) / 2
    inside = shade_of((center + middle * outward)[None, :])[1][0] == MAX_ITER
    low, high = (middle, high) if inside else (low, middle)
rim = center + low * outward


def place(u, v, distance):
    """Points of the fractal for patch positions u, v (0..1) and a distance from the rim."""
    return (rim + WIDTH * ((u - 0.5)[..., None] * around + (v - 0.5)[..., None] * along)
            + distance[..., None] * outward)


x, y = np.meshgrid(np.linspace(0, 1, SIZE), np.linspace(0, 1, SIZE))
distance = TROUGH + (CREST - TROUGH) * (waves(x, y) + 1) / 2
surface = place(x, y, distance)

# 1. The reference, and the steps it really took.
start = time.perf_counter()
reference, steps = shade_of(surface)
seconds = time.perf_counter() - start
print(f"1. Full computation, up to {MAX_ITER} steps: {seconds * 1000:.0f} ms for {SIZE * SIZE} points")
print(f"   steps per point: {steps.mean():.1f} on average, half of the points need {int(np.median(steps))} or fewer")
for more in (20, 50, 100):
    print(f"   points that need more than {more} steps: {100 * (steps > more).mean():.1f}%")
pictures = [(f"full, up to {MAX_ITER} steps", reference)]

# 2. A limit on the steps.
print(f"2. Limited steps (visibly off = color position off by more than {VISIBLE}):")
for limit in LIMITS:
    shade, _ = shade_of(surface, limit)
    mean, off = compare(shade)
    print(f"   up to {limit:>3} steps: mean difference {mean:.3f}, visibly off {off:.1f}% of the points")
    if limit in (30, 10):
        pictures.append((f"up to {limit} steps", shade))

# 3. Colors computed once on a grid, then looked up.
print("3. Colors from a grid:")
for side, deep in GRIDS:
    start = time.perf_counter()
    u, v, w = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side), np.linspace(CREST, TROUGH, deep),
                          indexing="ij")
    grid, _ = shade_of(place(u, v, w))
    bake = time.perf_counter() - start

    start = time.perf_counter()
    fu, fv, fw = x * (side - 1), y * (side - 1), (distance - CREST) / (TROUGH - CREST) * (deep - 1)
    iu = np.clip(fu.astype(int), 0, side - 2)
    iv = np.clip(fv.astype(int), 0, side - 2)
    iw = np.clip(fw.astype(int), 0, deep - 2)
    du, dv, dw = fu - iu, fv - iv, fw - iw
    shade = np.zeros_like(fu)
    for a in (0, 1):                    # blend of the 8 grid values around the point
        for b in (0, 1):
            for c in (0, 1):
                weight = (du if a else 1 - du) * (dv if b else 1 - dv) * (dw if c else 1 - dw)
                shade += weight * grid[iu + a, iv + b, iw + c]
    look = time.perf_counter() - start
    mean, off = compare(shade)
    print(f"   grid {side} x {side} x {deep} ({side * side * deep:>7} values): made in {bake:.1f} s,"
          f" looked up in {look * 1000:.0f} ms, mean difference {mean:.3f}, visibly off {off:.1f}% of the points")
    if side in (32, 128):
        pictures.append((f"grid {side} x {side} x {deep}", shade))

water = LinearSegmentedColormap.from_list("water", PALETTE)
fig, plots = plt.subplots(1, len(pictures), figsize=(3.6 * len(pictures), 4.0), facecolor=BACKGROUND)
for plot, (title, shade) in zip(plots, pictures):
    plot.imshow(shade, origin="lower", cmap=water, vmin=0, vmax=1)
    plot.set_title(title, color="white", fontsize=10)
    plot.axis("off")
plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_surface_cost.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_surface_cost.png")
plt.show()
