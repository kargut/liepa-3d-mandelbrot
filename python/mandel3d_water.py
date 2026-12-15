"""3D Mandelbrot experiment: water colors (deep blue -> green -> white foam).

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Every point gets a smooth "escape value": low = escapes at once (open water),
high = escapes slowly (close to the set, where the foam is).
The palette below turns that value into a color.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 500        # pixels per side of each picture
MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#02122b"),   # deep water
    (0.30, "#07407a"),   # blue
    (0.52, "#0f8a8c"),   # blue-green
    (0.68, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
INSIDE_COLOR = "#ffffff"   # points that never escape (solid foam)

# Pictures: title, which two axes vary (0=c1, 1=c2, 2=c3), fixed axis value,
# center of the view on those two axes, half-width of the view.
VIEWS = [
    ("lengthwise slice, c2 = 0",     (0, 2), 0.0,  (-0.5, 0.0), 1.6),
    ("cross-section, c1 = -0.5",     (1, 2), -0.5, (0.0, 0.0),  0.9),
    ("close-up of the rim",          (1, 2), -0.5, (0.60, 0.10), 0.06),
]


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


water = LinearSegmentedColormap.from_list("water", PALETTE)
water.set_bad(INSIDE_COLOR)

fig, plots = plt.subplots(1, len(VIEWS), figsize=(6 * len(VIEWS), 6.3), squeeze=False)
for plot, (title, axes, fixed, center, half) in zip(plots[0], VIEWS):
    u, v = np.meshgrid(np.linspace(center[0] - half, center[0] + half, SIZE),
                       np.linspace(center[1] - half, center[1] + half, SIZE))
    coords = [np.full_like(u, fixed) for _ in range(3)]
    coords[axes[0]], coords[axes[1]] = u, v
    value = escape_value(*coords)

    # log scale spreads the colors evenly between open water and foam
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(MAX_ITER)
    plot.imshow(shade, origin="lower", cmap=water, vmin=0.1, vmax=0.8,
                extent=[center[0] - half, center[0] + half, center[1] - half, center[1] + half])
    plot.set_title(title, fontsize=11)
    plot.set_xticks([])
    plot.set_yticks([])

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_water.png", dpi=110)
print("Saved", OUTPUT / "mandel3d_water.png")
plt.show()
