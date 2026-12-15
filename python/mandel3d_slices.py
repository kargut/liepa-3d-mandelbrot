"""3D Mandelbrot experiment.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -y,  yz = alpha*y + beta*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Renders 2D slices of the 3D set for several (alpha, beta) pairs.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 400        # pixels per side of each slice
MAX_ITER = 60     # iterations before a point counts as "inside"
ESCAPE = 8.0      # escape radius (2 is only proven for the classic set)

# (alpha, beta) pairs to compare - edit freely
PAIRS = [(0.0, 0.0), (0.707, 0.707), (1.0, 0.0), (0.0, 1.0)]

# Slices through the 3D space of c = (c1, c2, c3).
# Each entry: title, which two axes vary (0=c1, 1=c2, 2=c3), fixed axis value.
SLICES = [
    ("c1-c2 plane, c3 = 0.3", (0, 1), 0.3),
    ("c1-c3 plane, c2 = 0",   (0, 2), 0.0),
    ("c2-c3 plane, c1 = -0.5", (1, 2), -0.5),
]
RANGES = [(-2.2, 1.2), (-1.7, 1.7), (-1.7, 1.7)]   # view range for c1, c2, c3


def escape_time(c1, c2, c3, alpha, beta):
    """Number of steps until each point escapes (MAX_ITER = never escaped)."""
    a = np.zeros_like(c1)
    b = np.zeros_like(c1)
    c = np.zeros_like(c1)
    steps = np.full(c1.shape, MAX_ITER)
    alive = np.ones(c1.shape, dtype=bool)
    for i in range(MAX_ITER):
        a, b, c = (a * a - b * b + c1,
                   2 * a * b - c * c + 2 * b * c * alpha + c2,
                   2 * a * c + 2 * b * c * beta + c3)
        escaped = alive & (a * a + b * b + c * c > ESCAPE ** 2)
        steps[escaped] = i
        alive &= ~escaped
        a[~alive] = b[~alive] = c[~alive] = 0.0   # stop escaped points overflowing
    return steps


def render_slice(axes, fixed_value, alpha, beta):
    u_axis, v_axis = axes
    u = np.linspace(*RANGES[u_axis], SIZE)
    v = np.linspace(*RANGES[v_axis], SIZE)
    grid_u, grid_v = np.meshgrid(u, v)
    coords = [np.full_like(grid_u, fixed_value) for _ in range(3)]
    coords[u_axis], coords[v_axis] = grid_u, grid_v
    return escape_time(*coords, alpha, beta)


fig, plots = plt.subplots(len(PAIRS), len(SLICES),
                          figsize=(4 * len(SLICES), 4 * len(PAIRS)),
                          squeeze=False)
for row, (alpha, beta) in enumerate(PAIRS):
    for col, (title, axes, fixed) in enumerate(SLICES):
        image = render_slice(axes, fixed, alpha, beta)
        extent = [*RANGES[axes[0]], *RANGES[axes[1]]]
        plot = plots[row][col]
        plot.imshow(image, origin="lower", extent=extent, cmap="magma",
                    vmin=0, vmax=MAX_ITER)
        plot.set_title(f"alpha={alpha}, beta={beta}\n{title}", fontsize=9)
        plot.set_xlabel(f"c{axes[0] + 1}")
        plot.set_ylabel(f"c{axes[1] + 1}")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_slices.png", dpi=110)
print("Saved", OUTPUT / "mandel3d_slices.png")
plt.show()
