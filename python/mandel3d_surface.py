"""3D Mandelbrot experiment: surface test. Do waves pick up water colors from the fractal?

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

So far every picture was a flat slice of the fractal. Here the fractal is only
a 3D field of colors, and a surface with its own shape passes through it.
The surface is a patch of plain sine waves. The patch is placed just outside
the rim of the set and laid flat against it:
  - across and along the patch  ->  two directions along the rim
  - height of the wave          ->  distance from the rim
A trough stays TROUGH away from the rim. A crest comes as close as the CREST
value of its case; a negative value means the crest dips into the set.

Rows:    two places on the rim, each seen from above and from the side.
Columns: three CREST values, and one patch that is four times wider.
The script also prints the colors of troughs and crests, the share of foam,
and how much of the color is explained by the height alone.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 240        # points per side of the patch
MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
TROUGH = 0.30     # distance of the wave troughs from the rim

# Places on the rim: name, c1 of the cross-section, direction from the axis to the rim in radians.
PLACES = [
    ("place A, c1 = -0.125", -0.125, 0.6),
    ("place B, c1 = -0.5", -0.5, 0.165),
]
# Cases: title, width of the patch in fractal units, distance of the crests from the rim.
CASES = [
    ("crests stay 0.05 outside", 0.15, 0.05),
    ("crests touch the rim", 0.15, 0.0),
    ("crests dip 0.04 inside", 0.15, -0.04),
    ("patch four times wider", 0.60, -0.04),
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


def name_of(shade):
    """Name of the nearest palette color."""
    stops = np.array([position for position, _ in PALETTE])
    return NAMES[int(np.argmin(np.abs(stops - shade)))]


def explained_by_height(shade, height):
    """Share of the color differences that the height alone accounts for, in percent."""
    edges = np.quantile(height, np.linspace(0, 1, 41)[1:-1])
    group = np.digitize(height.ravel(), edges)           # 40 groups of equal height
    means = np.array([shade.ravel()[group == k].mean() for k in range(40)])
    left_over = ((shade.ravel() - means[group]) ** 2).mean()
    return 100 * (1 - left_over / shade.var())


water = LinearSegmentedColormap.from_list("water", PALETTE)
x, y = np.meshgrid(np.linspace(0, 1, SIZE), np.linspace(0, 1, SIZE))
height = waves(x, y)
low_part = height < np.quantile(height, 0.1)     # the lowest tenth of the surface
high_part = height > np.quantile(height, 0.9)    # the highest tenth

print(f"{'place':<22} {'case':<26} {'troughs':<18} {'crests':<18} {'foam':>6} {'by height':>10}")
fig, plots = plt.subplots(2 * len(PLACES), len(CASES), figsize=(3.6 * len(CASES), 5.6 * len(PLACES)),
                          facecolor=BACKGROUND, gridspec_kw={"height_ratios": [1, 0.62] * len(PLACES)})
for row, (place, c1, angle) in enumerate(PLACES):
    outward = np.array([0.0, np.cos(angle), np.sin(angle)])     # away from the set
    around = np.array([0.0, -outward[2], outward[1]])           # along the rim, around the axis
    along = np.array([1.0, 0.0, 0.0])                           # along the rim, along the axis
    center = np.array([c1, 0.0, 0.0])
    rim = center + find_rim(center, outward) * outward
    for column, (title, width, crest) in enumerate(CASES):
        distance = TROUGH + (crest - TROUGH) * (height + 1) / 2
        points = (rim + width * ((x - 0.5)[..., None] * around + (y - 0.5)[..., None] * along)
                  + distance[..., None] * outward)
        shade = shade_of(points)

        troughs, crests = shade[low_part].mean(), shade[high_part].mean()
        print(f"{place:<22} {title:<26} {troughs:.2f} {name_of(troughs):<13} {crests:.2f} {name_of(crests):<13}"
              f" {100 * (shade >= 0.999).mean():>5.1f}% {explained_by_height(shade, height):>9.0f}%")

        above, side = plots[2 * row, column], plots[2 * row + 1, column]
        above.imshow(shade, origin="lower", cmap=water, vmin=0, vmax=1)
        above.set_title(f"{place}\n{title}", color="white", fontsize=9)
        side.imshow(side_view(water(shade)[..., :3], height))
        for plot in (above, side):
            plot.axis("off")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_surface.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_surface.png")
plt.show()
