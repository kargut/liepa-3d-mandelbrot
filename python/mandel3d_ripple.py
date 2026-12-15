"""3D Mandelbrot experiment: a ripple ring, as a strip of frames.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Each frame is the cross-section (c2-c3 plane) at one value of c1.
Sliding c1 from about 0.42 downwards plays the part of time: a thin hollow
ring appears, thickens and fills in, the disc spreads and shrinks away, and
smaller rings follow.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 320        # pixels per side of each frame
MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
HALF_WIDTH = 1.0  # each frame shows c2 and c3 from -HALF_WIDTH to +HALF_WIDTH
COLUMNS = 7       # frames per row

# The value of c1 for each frame, in order.
FRAMES = [0.42, 0.40, 0.38, 0.36, 0.34, 0.31, 0.28,
          0.25, 0.1, -0.125, -0.5, -0.75, -1.0, -1.25]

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

axis = np.linspace(-HALF_WIDTH, HALF_WIDTH, SIZE)
c2, c3 = np.meshgrid(axis, axis)

rows = -(-len(FRAMES) // COLUMNS)
fig, plots = plt.subplots(rows, COLUMNS, figsize=(3 * COLUMNS, 3.25 * rows), squeeze=False)
for plot in plots.ravel():
    plot.axis("off")
for plot, c1 in zip(plots.ravel(), FRAMES):
    value = escape_value(np.full_like(c2, c1), c2, c3)
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(MAX_ITER)
    plot.imshow(shade, origin="lower", cmap=water, vmin=0.1, vmax=0.8)
    plot.set_title(f"c1 = {c1:g}", fontsize=10)

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_ripple.png", dpi=110)
print("Saved", OUTPUT / "mandel3d_ripple.png")
plt.show()
