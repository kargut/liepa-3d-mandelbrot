"""3D Mandelbrot experiment: surface test with a patch that follows the rim as it curves.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

In mandel3d_surface.py the patch of waves was flat, so it had to be small:
the rim of the set curves away from a flat patch. Here the patch bends with
the rim. The set is close to a body of rotation around the c1 axis, so:
  - along the patch   ->  the angle around the c1 axis (a full loop is possible)
  - across the patch  ->  c1, along the axis
  - height of a wave  ->  distance from the rim, measured straight away from the axis
For this the script first measures the rim: its distance from the axis for a
grid of angles and c1 values, RIM_STEP apart. Between grid points it blends.

Rows of the picture:
  1. the ribbon around the widest part of the set, a quarter of the loop
  2. the ribbon around the smooth part next to it, a quarter of the loop
  3. the whole body unrolled: the full loop, c1 from -0.70 to 0.25
Rows 1 and 2 are centered on angle 0, where the loop closes.
The script also prints the colors, how even they are around the loop, and what
a coarser measurement of the rim does.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
TROUGH = 0.30     # distance of the wave troughs from the rim
CREST = -0.04     # distance of the wave crests from the rim; negative dips into the set
WAVE = 0.05       # length of the main wave, in fractal units
RIM_STEP = 0.02   # the rim is measured on a grid with this spacing, in fractal units
COARSER = [0.06, 0.25]   # other spacings, for the comparison in the printed numbers
PIXEL = 0.0016    # size of one pixel of the picture, in fractal units

# Ribbons: title, c1 from, c1 to, typical distance of the rim from the axis, part of the loop shown.
RIBBONS = [
    ("ribbon around the widest part, c1 from -0.17 to -0.07", -0.17, -0.07, 0.85, 0.25),
    ("ribbon around the smooth part, c1 from 0.02 to 0.20", 0.02, 0.20, 0.60, 0.25),
    ("the whole body unrolled, c1 from -0.70 to 0.25", -0.70, 0.25, 0.60, 1.0),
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
NAMES = ["deep water", "blue", "blue-green", "green", "pale spray", "foam"]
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


def at(c1, angle, radius):
    """Escape value at the points given by c1, the angle around the axis and the distance from it."""
    return escape_value(c1, radius * np.cos(angle), radius * np.sin(angle))


def measure_rim(c1_from, c1_to, typical, step):
    """Distance of the rim from the axis on a grid: rows are c1 values, columns are angles.

    For each grid point the search walks towards the axis from far outside until
    it meets the set, then narrows that down. A 3 x 3 median removes single
    grid points where a thin thread of the set was hit.
    """
    columns = max(int(round(2 * np.pi * typical / step)), 8)
    rows = max(int(round((c1_to - c1_from) / step)) + 1, 2)
    angle, c1 = np.meshgrid(np.linspace(0, 2 * np.pi, columns, endpoint=False),
                            np.linspace(c1_from, c1_to, rows))
    angle, c1 = angle.ravel(), c1.ravel()
    rim = np.zeros(angle.size)
    todo = np.arange(angle.size)
    radius = 1.3
    while radius > 0 and todo.size:
        inside = np.isnan(at(c1[todo], angle[todo], np.full(todo.size, radius)))
        rim[todo[inside]] = radius
        todo = todo[~inside]
        radius -= 0.01
    low, high = rim.copy(), rim + 0.01
    for _ in range(8):
        middle = (low + high) / 2
        inside = np.isnan(at(c1, angle, middle))
        low, high = np.where(inside, middle, low), np.where(inside, high, middle)
    rim = low.reshape(rows, columns)
    padded = np.pad(rim, ((1, 1), (0, 0)), mode="edge")
    near = [np.roll(padded, shift, axis=1)[1 + down: 1 + down + rows]
            for shift in (-1, 0, 1) for down in (-1, 0, 1)]
    return np.median(near, axis=0)


def rim_at(rim, c1_from, c1_to, angle, c1):
    """The measured rim, blended between the four nearest grid points. The angle wraps around."""
    rows, columns = rim.shape
    fa = angle / (2 * np.pi) * columns
    fc = np.clip((c1 - c1_from) / (c1_to - c1_from) * (rows - 1), 0, rows - 1.001)
    ia, ic = np.floor(fa).astype(int), np.floor(fc).astype(int)
    da, dc = fa - ia, fc - ic
    ia, ib = ia % columns, (ia + 1) % columns
    return ((rim[ic, ia] * (1 - da) + rim[ic, ib] * da) * (1 - dc)
            + (rim[ic + 1, ia] * (1 - da) + rim[ic + 1, ib] * da) * dc)


def waves(angle, c1, typical):
    """Height of the surface, between -1 and 1. A whole number of waves fits around the loop."""
    around = int(round(2 * np.pi * typical / WAVE))
    turn, across = angle / (2 * np.pi), c1 / WAVE
    return (np.sin(2 * np.pi * (around * turn + 0.2 * across))
            + 0.6 * np.sin(2 * np.pi * (round(1.77 * around) * turn - 0.7 * across) + 1)
            + 0.35 * np.sin(2 * np.pi * (round(0.4 * around) * turn + 2.63 * across) + 2)) / 1.95


def shade_on(rim, c1_from, c1_to, angle, c1, height):
    """Position in the palette, 0..1, of each point of the surface. Inside the set is 1."""
    distance = TROUGH + (CREST - TROUGH) * (height + 1) / 2
    value = at(c1, angle, rim_at(rim, c1_from, c1_to, angle, c1) + distance)
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(300)
    shade = (shade - 0.1) / (0.8 - 0.1)                 # same color range as the water pictures
    return np.clip(np.nan_to_num(shade, nan=1.0), 0, 1)


def name_of(shade):
    """Name of the nearest palette color."""
    stops = np.array([position for position, _ in PALETTE])
    return NAMES[int(np.argmin(np.abs(stops - shade)))]


def numbers(shade, height):
    """Trough color, crest color, foam %, % explained by height, crest color in 12 parts of the loop."""
    low_part = height < np.quantile(height, 0.1)
    high_part = height > np.quantile(height, 0.9)
    edges = np.quantile(height, np.linspace(0, 1, 41)[1:-1])
    group = np.digitize(height.ravel(), edges)           # 40 groups of equal height
    means = np.array([shade.ravel()[group == k].mean() for k in range(40)])
    by_height = 100 * (1 - ((shade.ravel() - means[group]) ** 2).mean() / shade.var())
    parts = np.array_split(np.arange(shade.shape[1]), 12)
    part_crests = [shade[:, p][high_part[:, p]].mean() for p in parts]
    return (shade[low_part].mean(), shade[high_part].mean(), 100 * (shade >= 0.999).mean(),
            by_height, min(part_crests), max(part_crests))


water = LinearSegmentedColormap.from_list("water", PALETTE)
fig, plots = plt.subplots(len(RIBBONS), 1, figsize=(15, 9.4), facecolor=BACKGROUND,
                          gridspec_kw={"height_ratios": [1.2, 2.9, 3.8]})
print(f"{'rim grid':>8}  {'troughs':<16} {'crests':<16} {'foam':>6} {'by height':>10} {'crests around the loop':>24}")
for plot, (title, c1_from, c1_to, typical, shown) in zip(plots, RIBBONS):
    # the full loop, for the numbers and the picture
    columns = int(round(2 * np.pi * typical / PIXEL))
    rows = int(round((c1_to - c1_from) / PIXEL))
    angle, c1 = np.meshgrid(np.linspace(0, 2 * np.pi, columns, endpoint=False),
                            np.linspace(c1_from, c1_to, rows))
    height = waves(angle, c1, typical)

    print(title)
    for step in [RIM_STEP] + COARSER:
        rim = measure_rim(c1_from, c1_to, typical, step)
        shade = shade_on(rim, c1_from, c1_to, angle, c1, height)
        troughs, crests, foam, by_height, lowest, highest = numbers(shade, height)
        print(f"{step:>8}  {troughs:.2f} {name_of(troughs):<11} {crests:.2f} {name_of(crests):<11}"
              f" {foam:>5.1f}% {by_height:>9.0f}% {lowest:>14.2f} to {highest:.2f}")
        if step == RIM_STEP:
            picture = shade
            # the seam: color step from the last column to the first, against the steps between other columns
            steps = np.abs(shade - np.roll(shade, 1, axis=1)).mean(axis=0)
            print(f"{'':>8}  rim grid: {rim.shape[1]} x {rim.shape[0]} values."
                  f"  Color step across the seam {steps[0]:.3f};"
                  f" between other neighbor columns {np.median(steps[1:]):.3f} in the middle, {steps[1:].max():.3f} at most")

    # show a part of the loop, centered on angle 0 where the loop closes
    half = int(columns * shown / 2)
    picture = np.roll(picture, half, axis=1)[:, : 2 * half]
    plot.imshow(picture, origin="lower", cmap=water, vmin=0, vmax=1, aspect="equal")
    if shown < 1:
        plot.plot([half, half], [-4, -14], color="white", linewidth=1, clip_on=False)
        plot.set_title(f"{title}   (the mark shows where the loop closes)", color="white", fontsize=10)
    else:
        plot.set_title(title, color="white", fontsize=10)
    plot.axis("off")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_surface_follow.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_surface_follow.png")
plt.show()
